# CLAUDE.md — kinematics_analysis

This file tells Claude Code about this project. Read it at the start of every session.

---

## Project overview

Tongue kinematics analysis pipeline for dynamic foraging behavior videos in head-fixed mice.
Part of a research program studying LC-NE and catecholamine control of psychomotor behavior
at the Allen Institute for Neural Dynamics (AIND).

Primary analysis environment is Code Ocean (cloud). This local repo is for development
and code editing. Data lives on Code Ocean — do not expect data files to be present locally.

---

## Rules

- **Python 3.12.** Both branches (`wild`, `main`) run the
  Python 3.12 Code Ocean image as of 2026-09-25, so 3.10+ syntax (`X | None`, `match`) is fine
  in this repo's own code. Package versions are fixed by `environment/constraints.txt`
  (pandas stays 2.x until the NWB stack moves). Change a version there, deliberately, to
  upgrade it.
  Code headed for the library (`aind-dynamic-foraging-behavior-video-analysis`) must still
  run on Python 3.11.
- **Do not modify anything in `/environment`.** That folder controls the Code Ocean
  Docker build and should only be changed intentionally.
- **Do not modify `.codeocean/` config files.**
- **Branch behavior depends on which branch is active:**
  - `wild` — **development with Claude.** Agentic work with latitude: larger changes are
    acceptable, but commit frequently and summarize what changed.
  - `main` — **verified, working code only.** It gets there by merging `wild` into `main`
    once the changes have been run and checked. Do not commit to or push `main` unless the
    user explicitly asks for that promotion.
  - Retired, kept as tags (not branches): `archive/local-dev` (old careful-dev branch),
    `archive/main-py39` (main before its 2026-09-25 promotion to `wild`; Python 3.9 image,
    with AIND libraries pinned so it still builds) and `archive/pre-kinematics-core` (the repo on
    the pre-0.5.0 tongue pipeline, library pinned to v0.4.0, so the old and archived tongue notebooks
    run; their inputs are in data asset `3f03b848`, see `code/archive/README.md`). Restore one with
    `git switch -c <name> archive/<tag>`.
  - Merged into `wild` and deleted 2026-11-28 (history kept in `wild`): `fip-motion-energy`, `me-roi`,
    `kinematics-v052` (the move to library 0.5.3) and `kinematics-manuscript` (its outline is
    `docs/manuscript_outline.md`, last revised 2026-09-17).
- **Preserve existing function signatures** unless explicitly told to change them.
  Other notebooks may depend on them.
- **Do not delete or overwrite data loading cells** in notebooks — data paths are
  Code Ocean-specific and will differ locally.

---

## Repository structure

```
kinematics_analysis/
├── code/               # All analysis code — notebooks + flat modules
│   └── archive/        # Superseded/scratch notebooks (provenance only, not run)
│       └── reference/  # Collaborator notebooks kept for reference
├── data/for_local/     # Small local subset for development (see Data below)
├── inputs/            # Small input tables scripts read (session lists, asset maps); see its README
├── environment/        # Docker + postinstall scripts (DO NOT MODIFY)
├── metadata/           # Project metadata
├── .codeocean/         # Code Ocean config (DO NOT MODIFY)
├── CLAUDE.md           # This file
├── TODO.md             # Actionable work — read before starting anything
└── CHANGELOG.md        # Notable changes, newest first
```

**Local FIP environment:** `.venv-fip` (Python 3.12, created with `uv`) holds `rachel-analysis-utils@864550d`
(the Dockerfile pin), `aind-dynamic-foraging-data-utils@32e8dbe`, `aind-dynamic-foraging-basic-analysis@8ec194f`
and `aind_analysis_arch_result_access`, with versions held by the constraints file (built from `environment/py39-constraints.txt`, before the
2026-09-28 package upgrade; rebuild it against `environment/constraints.txt` to match the capsule). Use it
for `fip_*` notebooks that call Rachel's code locally. The older `.venv` (3.9) cannot install her package.
Since 2026-10-08 it also holds the video-analysis library (editable from the local clone, `video-clips` extra)
and PyAV, for `men_04`/`cue_me_maps.py`.

**Import constraint:** notebooks import repo modules by bare name
(`from data_loading import ...`), so active `.py` modules must stay **flat in `code/`**.
Only notebooks relocate into `archive/`, where they don't need to run.

---

## The library — `aind-dynamic-foraging-behavior-video-analysis`

Most domain code lives in an installable AIND library, not in this repo. Wherever `TODO.md`
says "the library", it means this one.

- **Repo:** `AllenNeuralDynamics/aind-dynamic-foraging-behavior-video-analysis`, default
  branch `main`. **Local clone:** `../aind-dynamic-foraging-behavior-video-analysis`.
- **Installed on Code Ocean** by `environment/Dockerfile` as an editable git checkout pinned
  to a commit. The pin is `v0.5.3` (`c904311`): the kinematics core
  (`kinematics.pipeline` + `kinematics.tasks.dynamic_foraging_tongue`) that replaced `tongue_analysis`,
  `tongue_kinematics_utils` and `video_clip_utils`. The repo's tongue code moved to it on branch `kinematics-v052`,
  rerun on Code Ocean 2026-11-25 (`docs/kinematics_core_handoff.md`, "Status"); 0.5.3 adds the `extremes` feature group the batch output
  needs (`kin_06`, `kin_07`). `fip_*` / `men_*` are unaffected.
  Before 0.5.0: tag `v0.4.0` (`a6bac04`, 2026-10-23): the video timing QC (added in `v0.1.0`,
  `41e5b59`) with `timing_verdict`, video screening, and `video_clips` (frame-exact clips and
  frames: `cut_event_clips`, `write_frames`; ffmpeg ≥ 5.1, which the image installs from
  conda-forge as 8.1.2 in `/opt/ffmpeg`). `v0.2.0` (`0e1c8df`) is the version before `video_clips`. Library
  changes reach the capsule only when that pin is moved deliberately, then the image rebuilt.
  To go back to the version before the QC, pin tag `pre-video-timing-qc` (`5738b32`). The QC
  corrects `time_raw` for drop/glitch sessions and refuses Harp clock-step sessions; see the
  library's `VIDEO_TIMING_QC_PLAN.md`.
- **Import path:** `aind_dynamic_foraging_behavior_video_analysis`. `requires-python = ">=3.9"`
  today; it will move to `">=3.11"` once every consumer capsule and branch is on 3.11+ (the
  library's `PYTHON_311_UPGRADE_PLAN.md`, Stage 3). This capsule's `wild` branch runs 3.12.
- Its `README.md` is the AIND template plus a "Scope" section stating what belongs in the
  library — read that section, then the module source.

| Library module | What it owns |
|---|---|
| `kinematics/` core (`pipeline`, `pose_io`, `signal`, `landmarks`, `segment`, `features`, `intervals`) | Any keypoint, from settings: pose → mask → smooth (per tracked run) → segments (`tracked_runs`, `zero_crossings`, `bouts`, …) → feature groups (`path`, `excursion`, `extremes` (0.5.3), `outbound`, `spectrum`), relative to a landmark; `pl.process`, `pl.write` / `pl.read`, `record.json`. Usage: the library's `KINEMATICS_GUIDE.md`; old → new map: `KINEMATICS_PLAN.md` |
| `kinematics/tasks/dynamic_foraging_tongue.py` | The tongue batch: `TONGUE_SETTINGS`, `run_batch` / `run_session` (timing QC, NWB trials and licks, session clock), `annotate_movements` (trial, `spans_go_cue`, lick columns), `summarize_trials`, `quality` / `quality_summary` (the `record.json → quality` contract), `trial_windows`, `find_labeled_video`, `cut_trial_clips`. Writes `<root>/<session>/`: `pose, kinematics, landmarks, movements, submovements, bouts, trials, licks, events` + `record.json` |
| `kinematics/tongue_lickometer_utils.py` | Spout-*contact* lick detection and event scoring — `detect_licks`, `calculate_metrics`, `calculate_metrics_witheventkeys`; used by `val_02`/`val_03` |
| `kinematics/kinematics_nwb_utils.py` | Session-ID parsing, NWB file lookup |
| `ephys/tongue_ephys.py` | Raster/PETH machinery — `make_rp_and_events`, `compute_psth`, `RasterPlotter`, `load_intermediate_data` (the session tables above), `get_events_dict` (`firstMove` from `movements.start_time`), `get_session_prefix` |
| `video_alignment.py` | Clocks and frames: `behavior_time_to_frame_index`, `event_frame_ranges` (events → frame windows on corrected per-frame times), `read_trial_times`. Its constant-offset `video_time` conversions (`compute_video_session_offset`, `session_time_to_video_time`, …) are deprecated from 0.4.0 |
| `video_clips.py` | Frame-exact clips and frames by index (≥ v0.3.0, `video-clips` extra, ffmpeg ≥ 5.1): `cut_clip(s)`, `cut_event_clips` and `write_frames` (0.4.0), frames for labeling |
| `TransferToNWB.py` | Bonsai JSON/mat → NWB (a copy also sits in `code/`) |

### Library vs repo boundary

Decided 2026-09-17 (the library records the same rule in its `README.md`, "Scope").
One test: **would another AIND project doing tongue kinematics want this, unchanged?**

- **Library:** code that produces or annotates the per-session tables
  (`movements`, `kinematics`, `trials`, `licks`, `landmarks`, `pose`, `record.json`), runs in the batch
  pipeline, or is generic to tongue-kinematics
  sessions — keypoint I/O and filtering, segmentation, aggregation (including `out_*`),
  trial/lick annotation, QC stats, lick detection, video/NWB lookup, clip extraction,
  raster/PSTH primitives. It must stay stable: other consumers take `main` when they move their pins.
- **This repo:** analysis built *on top of* the intermediates for the LC-NE RT-encoding
  question — encoding models, per-unit registries, spatial topography and axes, figure style.
  Free to churn.
- **Plots:** the library's plot functions are pipeline QC artefacts written to disk by
  `analyze_tongue_movement_quality`. They carry no styling contract and are not used for
  figures shown in notebooks here; presentation plotting is this repo's job (`plotstyle.py`,
  `plot_utils.py`, `encoding_plots.py`). Do not restyle the library's plotters and do not add plotters there.
- **Contracts:** a file the library writes and this repo reads is declared next to the writer
  and read through the accessor, never by path — the session quality in `record.json` is read via
  `pipeline.is_done` / `dynamic_foraging_tongue.quality_summary` in `data_loading.session_quality`
  (used by `build_all_tongue_movements.py`).
- **Ambiguous cases** stay here until a second consumer appears: `build_trial_features` (its
  column set is chosen for this project's encoding models), `kin_06`'s landmark plot. The bout
  helpers (`annotate_movement_bouts`, `classify_bout_times`) got their second consumer (`men_00`)
  and moved to `behavior_utils.py`; they are library candidates (a library PR).
- **Layering** is written into the module docstrings on both sides
  (`tongue_kinematics_utils`, `tongue_lickometer_utils`, `tongue_ephys` in the library;
  `ephys_utils` here). Library changes go on a branch of the library repo as a PR; the capsule
  picks them up on the next image rebuild, so batch library changes and rebuild once.

---

## Key notebooks and scripts

*(Update this section as files are added or renamed.)*

Analysis notebooks are numbered series, each a linear line of questioning on one topic.
Many are **Code Ocean-only** — they use per-session intermediates absent from `data/for_local/`
and guard those sections behind an `IS_CO` skip so they still run clean locally.

### `kin_*` — tongue kinematics (behavior only)

| Notebook | Question |
|---|---|
| `kin_00_movement_qc` | What is noise vs. real tongue movement? (See the noise-definition note below.) |
| `kin_01_population` | How are movement parameters distributed across sessions? |
| `kin_02_latency` | How does latency vary with cue-response ordinal k, and does it decompose as RT ≈ RT₁ + (k−1)·Δt? |
| `kin_03_umap` | Discrete clusters or continuous structure in movement kinematics? |
| `kin_04_timecourse` | Does movement vigor drift across a session, or track reward? |
| `kin_05_nonlick_movements` | Do the lickometer and video streams describe the same events — and what are the movements that aren't licks? |
| `kin_06_lick_geometry_choice` | Does the direction of a preparatory movement predict which spout is licked? |
| `kin_07_value_encoding` | Do behavioral-model latents (Q, RPE) show up in *how* the tongue moves? |
| `kin_08_nose_jaw_movement` | How do `nose_tip` and `jaw` move, and what is noise in their positions? §1 (Code Ocean) ranks sessions by nose/jaw tracking and exports example sessions (`scratch/nose_jaw_sessions/`; locally `data/for_local/nose_jaw_sessions/` or `NOSE_JAW_ROOT`); then for one session: raw traces, likelihood, positions and principal axes, frame-to-frame steps, video frames (CO), spectra and speed at several smoothing cutoffs by lick context, jaw relative to nose, position around licks; §11 distance from the usual position by likelihood band (and nose frames at 0.5–0.9), and whether low-likelihood positions sit at the image centre (§11b); §12 grooming flag from the paw keypoints (paw near the jaw median) and the share of confident jumps inside it. Toward default settings and quality numbers for these keypoints |
| `kin_09_readiness_vigor` | Are readiness (first-movement RT) and vigor (outbound peak speed adjusted for `amplitude`) separable trial to trial, and do they follow reward history on different timescales? A1 and A2 of `docs/readiness_vigor_plan.md`: trial table and inclusion (`readiness_vigor`), RT floor, amplitude adjustment, what the first movement is; RT × vigor correlation raw / detrended / differenced; reward-history kernels (lag-1 dominance, τ); `q_sum` and previous-trial RPE (`model_latents`). Trial types from `trials.parquet` only (responded = `animal_response`, rewarded = `earned_reward`; extra rewards and their next trial excluded). Also: reward-integration time constant (the A2 verdict reads it; lag-1 dominance is biased to the stronger kernel), staying vs switching, time since the last movement, RT × vigor coupling beyond the shared drivers. Locally needs the trial tables from `export_trials_for_local.py` in `data/for_local/kinematics_tongue_v053/`; without them the analysis cells skip. Results: `docs/readiness_vigor_results.md` |

### `eph_*` — LC units × tongue kinematics

| Notebook | Question |
|---|---|
| `eph_00_single_unit_inspection` | Per-unit rasters/PETHs — the visual entry point |
| `eph_01_monovariate_rt` | Does reaction time predict spike count? |
| `eph_02_monovariate_kinematics` | Does spike count predict tongue kinematics? |
| `eph_03_partial_correlations` | Is kinematics encoding RT-independent, or shared variance? |
| `eph_04_spatial` | Where in CCF do RT and kinematics encoders cluster? |
| `eph_05_temporal` | When, relative to the go cue, does RT-predictive firing occur? |
| `eph_06_behavioral_comparison` | RT encoding vs. the AIND behavioral model ("Sue") outputs |
| `eph_07_bout_encoding` | Do units respond differently to within-trial vs. ITI movement bouts? |
| `eph_08_waveform_axis` | Poster figure: \|T_rt\| vs. each unit's projection onto the waveform axis |
| `eph_09_structural_axes` | Does the RT-encoding gradient align with waveform / MERFISH / projection-target axes? |
| `eph_10_premovement_readiness` | Does pre-cue LC firing (−1–0 s) track readiness (RT) rather than vigor, and how does it relate to reward? A3 of `docs/readiness_vigor_plan.md`, on `kin_09`'s trial table joined to `all_counts_df` by session prefix: `fit_encoding` on all trials vs trials without movement in the window; detrended coupling against circular shifts of the behaviour (`su.rank_corr_shift_null`); split-half reliability; reward history, RPE and a population mediation; unit properties; recent movement and the 0–0.2 s window (movement-locked on fast trials). Runs locally on the cached `all_counts_df` |
| `eph_11_spike_count_timing_rt` | Does LC spike count or spike timing predict when the movement starts? RT as time-to-event, only spikes before onset − 25 ms guard. Models M0 movement drives LC, M1 count, M2 timing (trigger), M3 pre-cue state, M4 shared cause; §4 firing on fast/slow trials aligned to cue and onset + cue- vs movement-locked Poisson GLM, §5 discrete-time hazard (count / timing / pre-cue / synchrony, each given the others; held-out comparison; lag kernel), §6 count-preserving spike jitter against a null jittered the same way, §7 behavioural and population controls, §8 guards 0/25/50 ms, §9 answer table; trial-shift null; units primary, leave-one-mouse-out. Spike times on Code Ocean; §4–9 run locally from the cached results in `data/for_local/eph_11/`; machinery in `spike_rt.py`. Replaced `eph_11_movement_free_rt_encoding` (2026-11-30) |
| `eph_12_lc_rt_encoding` | Does LC spiking encode RT? One rule (a count window is used only on trials whose movement starts ≥ 25 ms after it ends), one statistic (`srt.rt_corr`: Spearman r of the spike measure and log RT, each minus its 50-trial running median, trial-shift p; r > 0 = more spikes, slower), units as the level of inference with leave-one-mouse-out. §1 RT distribution, population rate, RT-sorted raster; §2 baseline count (−1–0 s); §3 burst count (trials with no spike included), spike or no spike, and first-spike time with the count fixed at one (0–40 ms); §4 the statistic in 50 ms sliding windows on trials not yet moving, and RT-sorted firing; §5 sign across trial halves and epochs, baseline and burst each given the other, who the units of each sign are and in which mice; §6 held-out R² against reward history and previous RT, robustness table; §7 model table; §8 the main tests with RT to the first lick (same trials, and trials chosen by the lick). Runs locally in ~1 min on `data/for_local/eph_spikes/` (`export_spikes_for_local.py`). Plan and results: `docs/lc_rt_encoding_plan.md`, `docs/lc_rt_encoding_results.md` |

`eph_01`–`eph_04` and `eph_06` all write into `PerUnitStatsRegistry`, so their per-unit
T-statistics compose and can be compared across analyses. Add new per-unit measures through
`encoding_methods`/the registry rather than inline, so they compose too.

### `fip_*` — fiber photometry

Grouped by kind of analysis (reorganized 2026-10-08; the former `fip_00`–`fip_09` and where each
part went are listed in `code/archive/README.md`). All read the CSV-curated assets
(`DANE_3channels_curated`, `DANE_4channels_curated`; found by `fu.fip_asset_roots`, which prefers Rachel's
combined `DANE_bilateral` when it is attached) through `fu.load_pairs`, one hemisphere per
animal (97 sessions, 9 animals); the ones with movement add bottom-camera ME through
`fu.add_motion_energy` (88 sessions). Same conventions throughout: 20 Hz grid; DA and NE z-scored
per session; ME in SDs above its session floor, max(0, ME − p1) / SD (`fu.normalise_me`, decided
2026-10-22 in `men_03`; the `men_*` notebooks use the same scale via `ME_NORM = "floor_sd"`), with ME
onsets detected on the z-scored trace; animal means, Wilcoxon on animals, + lag = NE later; DA vermillion, NE blue, ME dark
grey, rewarded orange, unrewarded grey. All run locally on `.venv-fip` (kernel `kinematics_fip`,
which sets `ME_DATA_ROOT`, read as `FIP_DATA_ROOT`).

**Data locations (`fip_*`, `men_*`, the ME scripts)** come from `fip_utils` and follow the capsule
layout: `fu.DATA_ROOT` = `data/` (on Code Ocean `/root/capsule/data`; locally `$FIP_DATA_ROOT`, or
`$ME_DATA_ROOT`) holds the FIP asset(s) and the ME table; `fu.CACHE_ROOT` = `scratch/` (or
`$FIP_CACHE_ROOT`) holds the caches (`fip/`, `men_00/`, `men_04/`, `men_06/`) and `fu.FIG_ROOT` =
`scratch/figures/`. No notebook carries its own paths.

| Notebook | Question |
|---|---|
| `fip_10_correlation` | How closely do DA, NE and ME co-vary over a session? DA × NE cross-correlation and coherence (all sessions); DA–NE, DA–ME, NE–ME on the ME sessions: one session, summary, each signal × ME per animal, coherence by band |
| `fip_11_transients` | Large DA/NE transients with and without a partner (rate, solo fraction vs chance, coupling, by size and context, schematic); solo fraction at other thresholds; lag and size of matched pairs; ME around shared and solo transients (window mean and peak) |
| `fip_12_movement_events` | DA, NE and ME at ME onsets; at instructed lick bouts (by outcome), uninstructed lick bouts and movement without licking |
| `fip_13_task_me_regression` | Task-model regression (FIR kernels for go cue, outcomes, licks) with and without lagged ME: R² and the ME increment vs shifted ME; the model drawn for one session; fitted kernels; DA–NE r with task and ME removed; DA–NE r by timescale, raw and task-residual |
| `fip_14_task_model_variants` | `fip_13`'s regression with three task models (events; events + licks; events + RPE), each with and without ME lags −1…4 s, from one superset Gram matrix per session: R², ME increment per model and span, lick increment, RPE increment vs shuffled values and its kernels, one session, every kernel |
| `fip_15_task_responses` | Task-aligned DA and NE through Rachel's pipeline (`dummy_nwb`, `get_average_signal_window`, `event_triggered_response`, `Qch-binned3`): traces by outcome and by RPE group, trial-by-trial coupling of response size and go-cue peak latency, one figure per window (Rachel 0.33–1 s; early/late/full). Inputs cached (~15 min first build) |
| `fip_16_rpe_coding` | Outcome and RPE terms of DA and NE (`fu.fit_rpe_terms`) in three windows and at every time point; DA vs NE coefficients (trial, session, animal); DA–NE trial coupling beyond outcome + RPE, with controls; pre-cue baselines vs value and their coupling; RPE terms of DA, NE and ME and with post-outcome ME as a covariate |
| `fip_17_rpe_split` | Rachel's RPE slopes split trials by RPE sign; splitting by outcome differs only for unrewarded trials with Q_chosen = 0 (1%). Where they come from (forget rate fit at 1.0; before the first reward), what they look like, and how moving them changes the slopes. Rachel's functions throughout |
| `fip_18_iso_correction` | Moved 2026-11-23 to the personal repo `fip-controls` (`../fip-controls`, `notebooks/01_iso_correction.ipynb`), with `fip_isosbestic_todo.md` (now its `TODO.md`) and the `scratch/fip_18/` cache. The NWB-stage functions it uses (`fu.load_nwb_stages`, `fu.load_pipeline_qc`, `fu.iso_beta_steps`, `fu.iso_denoise`) stay in `fip_utils` and were copied there |
| `fip_19_readiness` | Do pre-cue DA and NE track the next first-lick RT, and does reward history reach RT through them? The FIP version of A3 (`eph_10`): trial types via `rv.trial_outcomes` (`reward_before_choice` rebuilt as reward time < choice time without extra reward); detrended Spearman with `su.rank_corr_shift_null`, all trials and trials without an ME onset before the cue; ME-onset latency as a second readiness measure; τ scan and reward → pre-cue level → RT mediation; early (0–0.3 s) and peak cue response vs RT on RT > 0.3 s trials. Lickometer RT (contact), no vigor. Runs locally on `.venv-fip` in a few minutes |

### `men_*` — motion energy (behavior only)

| Notebook | Question |
|---|---|
| `men_00_motion_energy_description` | What does motion energy (bottom and side cameras, aligned ME table) look like against the task? Lick-triggered clock check; trial averages by go cue and choice; rewarded vs unrewarded; responded vs no response; instructed (≤2 s after go cue) vs uninstructed lick bouts; ME events with vs without licking against a shifted-lick chance level; running mean over the session; reward/failure streaks. Reads trials/licks from the CSV-curated FIP assets (no photometry). Runs locally on `.venv-fip` given `FIP_DATA_ROOT` |
| `men_01_motion_energy_qc` | Motion-energy QC: an example session with task events; timing QC (correction categories, frames lost, the clock error a row-count clock would accumulate, the lick-triggered clock check by correction); image-quality QC (reference frames from the library's session cards, overexposure, brightness); what the QC removes per mouse and camera; ME scale, onset rate and bottom-vs-side agreement; what sets the ME floor (bottom camera, 500 Hz): spectra with the encoder's lines (I-frame every 250 frames → 2 Hz comb, P-frame every 4th → 125 Hz), share of ME power above 10 Hz by mouse and date, the floor across the session in the sessions with a flickering reflection, and the `make_me_noise_clips.py` clips. Uses `men_00`'s cache; reference frames need the library's local screen folder (`VIDEO_SCREEN_DIR`) |
| `men_02_value_from_video` | Does ME before the outcome predict Q_chosen trial by trial? Three ME windows (−2…−1 and −1…0 s before the go cue; go cue → first lick) and log RT: ME by Q_chosen tercile; per-session r with Q_chosen, tested by sign across animals; cross-validated R² (least squares, 5 contiguous blocks). Shares `men_00`'s cache; runs locally on `.venv-fip` in ~1 min |
| `men_03_me_normalization` | How to scale ME so it is never negative and comparable across sessions? (Decided 2026-10-22: floor ÷ SD for ME traces, levels, responses and regressions; z-score for onsets; DA/NE z-scored.) Bottom-camera ME of the 88 FIP sessions on three `fu.normalise_me` scales (z-score; ÷ SD; floor ÷ SD = max(0, ME − p1) / SD): example traces; the floor (5th percentile per 60 s window, no onsets) on each scale and across the session; SD vs movement; fast fluctuation (share above 10 Hz) against the SD (10 Hz low-pass) and the floor; `fip_12` §1–2, `fip_11` §4 and `fip_16` §6 rerun on each scale, and the analyses the scale cannot change. Runs locally on `.venv-fip` in ~8 min |
| `men_04_cue_evoked_motion_maps` | Where in the image is the ME of the first 150 ms after the go cue (`men_00` §9b's ~12 ms jump and ~30 Hz ringing)? 500 Hz cue-triggered ME per session (jump, fast part; responded vs no response); per-pixel \|frame difference\| maps at each 2 ms lag from frame-exact clips around 100 go cues, one session per mouse; ME by image region (face/body edge, whiskers above and below the snout) and its 15 Hz high-pass; peak times of the high-passed ME per session and mouse, with a check of the search start; the side camera's whole frame and whisker-pad box at 500 Hz next to the bottom camera; whether the 15 Hz high-pass makes the ~24 ms peak from a smooth rise (fitted rise per mouse, filtered); the jump against box, rig version, go-cue level and attenuation, camera settings, sex and age (`mu.session_settings`, from the raw assets' JSON on S3); the maps and region peaks on a second session per mouse; commands for slowed cue-aligned clips (`make_me_example_clip.py`). Runs locally on `.venv-fip` given `FIP_DATA_ROOT` and S3 access; first run cuts the clips (~1 h for both sessions per mouse) |
| `men_05_camera_agreement` | How closely do bottom- and side-camera ME agree? Whole-session r and cross-correlation; r in 60-s windows across the session (with lick rate); r in task periods (0–2 s after the go cue) vs inter-trial and in lick bouts vs no licking, with the ME level and within-period spread of each camera. Uses `men_00`'s cache; runs locally on `.venv-fip` in ~1 min |
| `men_06_whisker_pad_me` | What does the side camera's whisker-pad ROI trace (`SideCameraRight:whiskerpad_box`, asset `e542022e`) look like next to the whole-frame bottom and side traces? The box on one frame per mask group (`write_frames`); one session and whole-session r for each pair of traces; ME around the go cue, choice, licks and lick-bout onsets; the `floor_sd` floor of each trace (per session, raw ÷ SD, spread across the session, window floor over time); whisker-pad ME events without licking (rate, context, all three traces around them); those with no bottom-camera event; 500 Hz spectra after them against still windows, per animal, and the rise in the whisking band (16–30 Hz in ME: 8–15 Hz whisking, doubled since ME is unsigned); a whisking index over time (16–30 Hz against 2–8 Hz power in 0.5 s windows) around task events; the pad's timing around licks (500 Hz lick-triggered peaks, cross-correlation with the side whole frame in bouts); where in the image the 16–30 Hz rise is (per-pixel band power from clips after events without licking and at still times, one session per mouse; a region chosen on half the clips and tested on the other). 64 sessions, 8 mice; own cache (`scratch/men_06/`, men_00's layout). Runs locally on `.venv-fip` in ~2 min once cached (§7–9 reread the 500 Hz traces); the first run builds the cache, fetches 6 frames and cuts ~960 clips from S3 (~1–2 h) |

### `val_*` — detection validation

| Notebook | Question |
|---|---|
| `val_02_lickometer` | Can Lightning-Pose detect a lick *defined as tongue–spout contact*? The repo's only measure of **precision** (the library's `coverage_pct` path is recall-only) |
| `val_03_missed_licks` | The converse — when the lickometer misses a lick, does pose tracking see it? |
| `val_04_lickometer_qc` | The answer to #96 — per session, what fraction of *contact-like* tongue excursions (calibrated against that session's lickometer-confirmed contacts) have no lickometer event, split by lickometer context (skipped beat / silent bout / bout edge / isolated), with gates and flags. Runs locally on the exported event tables in `data/for_local/` |
| `val_05_lickometer_qc_methods` | The analyses behind every choice in `val_04`: where the raw pose/lickometer disagreement comes from (pre-trial, disengaged tail, keypoint jitter at the spout), depth/dwell of confirmed vs unconfirmed excursions, matching (onset vs closest approach, window, one-to-one vs any-in-window, alignment), the skipped-beat test, sensitivity of the ranking. `val_03` is the earlier long-form workup |

### Model quality / methods evaluation

- `pixel_error.ipynb` — keypoint-tracking pixel error vs. confidence (Lightning-Pose accuracy)
- `kin_sandbox_core.ipynb` — playground for the library's kinematics core on processed sessions
  (what a session folder holds, one lick frame by frame, per-trial summaries, rerunning with other
  settings, adding a feature group)
- `verify_kinematics_v053.ipynb` — Code Ocean check of the 0.5.x batch against the pre-0.5.0 outputs
  (spanning movements, quality filter and ephys sessions lost, `out_duration` filters, pooled movements
  matched one to one, per-trial features and `firstMove`, `all_counts_df`). Run once after the batch
- `check_kin02_kin05_trials.py` — one-off Code Ocean script: old vs new pooled movements trial by trial, for
  `kin_02` (cue-response trials, k, lick latency) and `kin_05` (movements per trial). Results in `TODO.md`
- The pre-0.5.0 session-selection and pipeline-walkthrough notebooks (`test_session_quality_analysis`,
  `model_quality`) are in `archive/`

### Pipeline / data generation

`run_batch_analysis.py` (the capsule's run script: library `dynamic_foraging_tongue.run_batch` over
`pred_csv_list_20250113.json` into `kin_utils.KINEMATICS_ROOT`, `ignore_trial_errors=True`, then the pooled
tables) · `build_all_tongue_movements.py` (per-session `movements.parquet` + trial columns → quality filter →
`all_tongue_movements_v053.parquet`, and `all_landmarks_v053.parquet`) · `run_capsule.py` /
`TransferToNWB.py` / `backup_nwb_utils_dynamicforaging.py` · `build_me_table.py` (aligned
motion-energy table for the FIP sessions, run in a cloud workstation and saved as asset `e542022e` (2026-10-28, mounted
`fip_motion_energy_aligned`; aind-motion-energy 0.4.0 with the side-camera whisker-pad ROI): whole-frame `me_clean` plus `me_clean_<roi id>`
per ROI and a copy of the ROI masks; ME files of either aind-motion-energy version read through `me_results.py`, which
adds the leading NaN to 0.3.0's N−1 values and leaves 0.4.0's N rows as written; `build_me_asset_map.py`
maps sessions to ME assets, `check_leading_lost_frames.py` is the lick-triggered-ME timing check;
all three read S3 through `s3_utils.py`; see `fip_me_aligned_table_plan.md`) · `export_trials_for_local.py` (Code Ocean: the pooled sessions' `trials.parquet` into `scratch/for_local/kinematics_tongue_v053/`, for local `kin_09` runs) · `export_spikes_for_local.py` (Code Ocean: the filtered LC units' spike trains on the session clock, with the session table and unit table, into `scratch/for_local/eph_spikes/`; download to `data/for_local/eph_spikes/` for local spike analyses, first `eph_12` in `docs/lc_rt_encoding_plan.md`) · `make_me_example_clip.py` (frame-exact two-camera clip with task events and ME, cut with the library's `video_clips.cut_clip`; `--roi` outlines a side-camera ROI and adds its trace, `--marks-csv` marks times such as `men_06` §5's events, `--playback-fps` slows it down; session time → frame via the table's corrected `harp_time`, frame → MP4 time via `aind_video_utils`; video URL from `cue_me_maps.video_url`; runs on `.venv-fip`) · `make_me_noise_clips.py` (`men_01` §6: bottom-camera clips of sessions with low and high ME floors cut with the library's `video_clips.cut_clip`, frame and quiet-second |frame difference| images, 500 Hz brightness and spectra, the encoder's frame types via `ffprobe`; `.venv-fip`) · `me_session_accounting.py` (per mouse: FIP sessions with usable bottom/side ME, alone and with the same-side DA + LC pair and the 97-session analysis set, and excluded cameras by QC category; reads only `inputs/me_sessions_fip_curated.csv` and `inputs/video_screen_fip.csv`, writes `docs/me_session_accounting.md`).

### Repo modules (`code/*.py`, flat by necessity)

| Module | What it owns |
|---|---|
| `signal_utils.py` | Generic time series (numpy/scipy, no domain code), imported as `su`: `zscore`, `floor_scale` (SDs above a low percentile, clipped at 0), `threshold_onsets` (run length in samples or s), `bin_to_grid`, grid `peri_event_grid` / `window_mean_grid`, `rolling_mean`, `rolling_corr`, `interval_mask`, `norm_xcorr` / `circular_xcorr` (**one lag convention: `norm_xcorr(a, b)` peaks at + lag when `a` is later**), `xcorr_shift_null` / `coherence_shift_null` / `band_corr_with_null`, `rank_corr_shift_null` and `running_median_detrend` (per-trial sequences), `detect_transients`, `nearest_partner`, `near_any`, `coincidence_null` |
| `stats_utils.py` | Pooling and tests, imported as `st`: `mean_sem` (ddof=1, per-point n), `group_means` (sessions → animals), `animal_means`, `wilcoxon_animals`, `corr`, `shift_p` / `shift_z`, `cluster_test`, `hier_bootstrap` (wraps `aind_hierarchical_bootstrap`; session-weighted), `fdr_bh` / `wilson_ci` (statsmodels), `stars`, `fmt_p` |
| `plot_utils.py` | Summary plots, imported as `pu`: `plot_mean_sem`, `plot_etr` (tidy ETR → mean ± SEM), `strip_by_measure`, `strip_by_animal`, `animal_styles`. Style itself stays in `plotstyle.py` |
| `behavior_utils.py` | Task behaviour shared across series, imported as `bu`: `lick_bouts` (library `annotate_lick_bouts`, 0.7 s gap), `annotate_movement_bouts` / `classify_bout_times` / `get_session_bout_times`, `label_context` (rewarded / unrewarded / cue-no-response / licking / quiet) |
| `data_loading.py` | Session/unit QC and inclusion filters: `session_quality` / `passes_quality` / `load_session_quality_filter` (lick coverage > 0.90, median movement duration > 0.06 s, from `record.json`), `filter_ephys_units`, `load_units_with_spike_times` |
| `ephys_utils.py` | `AnalysisConfig`, spike counting (`count_spikes`, `count_spikes_in_window`), `session_offset`, `load_example_session_and_unit`, session bundles, `build_all_counts_df`, `build_trial_features` |
| `encoding_methods.py` | Generic per-unit encoding — `AnalysisSpec`, `fit_encoding`, OLS/GLM/Spearman/partial |
| `per_unit_stats_registry.py` | Results store + FDR + cross-analysis `compare`; used by `eph_01/02/03/04/06` |
| `encoding_plots.py` | Stateless plot functions for encoding results |
| `spatial_encoding.py` | `SpatialEncoder` — CCF maps, spatial-dependence permutation tests. **No axis fitting** |
| `spatial_axes.py` | Fitting/comparing 3-D gradient *directions* — linear/CCA/LDA + bootstrap, `compare_bootstrap_directions`, `cone_half_angle`. Coordinate-frame agnostic (takes plain Nx3) |
| `ccf_utils.py` | CCF conversions — `pir_to_lps`, `ccf_pts_convert_to_mm`, `project_to_plane` |
| `plotstyle.py` | Figure standards — `apply_style`, `style_ax`, `save_fig`, Okabe-Ito colors |
| `kin_utils.py` | Where the tongue data live (numpy/pandas only): `KINEMATICS_ROOT` (the library batch, one folder per session), the pooled table names `POOLED_MOVEMENTS` / `POOLED_LANDMARKS` / `POOLED_MOVEMENTS_OLD` and `pooled_path` (Code Ocean scratch, else `data/for_local`); `session_root` (`KINEMATICS_ROOT`, else the local copies in `LOCAL_SESSION_ROOT`); `coerce_bool` |
| `readiness_vigor.py` | Readiness-vs-vigor trial table, imported as `rv` (`kin_09`, `eph_10`): `build_trial_table` (one row per trial: first-movement RT and `out_*`, cue-response RT, log measures, `vigor` = residual of log `out_peak_speed` on log `amplitude` per session, `vigor_path`), `first_movement_trials`, `trial_outcomes` (from `trials.parquet`: responded, earned reward, `extra_reward` / `reward_before_choice` as `outcome_unusable`, `after_unusable`, `outcome_block`), `spanned_trials`, `engaged_through`, `inclusion_summary`, `reward_history` (exponential, undefined near unusable outcomes), `movement_before_cue` (movement in a pre-cue window, time since the last movement); `trial_outcomes` also gives `choice` and `switch`; the plan's constants (`RT_FLOOR_S` 30 ms, `AMPLITUDE_COL`, engagement window). numpy/pandas only |
| `model_latents.py` | Behavioural-model latents per trial (`kin_07`'s functions; `kin_07` keeps its copies): `fetch_model_latents`, `attach_model_latents_to_trials`, `derive_value_latents` (`q_sum`, `q_diff`, `chosen_prob`, …), `load_session_trials`, `build_trial_latents`, `add_previous_trial_rpe`; `AGENT_ALIAS` |
| `spike_rt.py` | `eph_11`'s spike count vs timing machinery, imported as `srt`: per-trial spikes (`trial_spikes`, `merge_trials`, `sync_flags`), discrete-time hazard design with spikes before onset − guard (`hazard_design`: `cum`, `recent`, `first_*`, `tonic`, `sync_cum`, `other_cum`, lag kernel), Newton/IRLS logistic and Poisson fits (`fit_glm`), contrasts with a trial-shift null (`contrast_stats`, `shift_test`), `cv_loglik`, `jitter_spikes` (count-preserving) and `jitter_test` (null jittered the same way), `aligned_rates` (cue- and onset-aligned rates on fast / slow trials), cue- vs movement-locked GLM (`cue_move_stats`), `unit_summary` / `lomo`. For `eph_12`: windowed counts and first-spike time per trial (`window_counts`, `first_spike_latency`, `trial_measures`), the rule (`eligible`), the statistic (`rt_corr`, `unit_tests`), `cue_rates` (rates cut at each trial's onset − guard), `cv_r2`, `half_r`, `quantile_means`, `summary_line`. numpy/pandas/scipy only |
| `lickometer_qc.py` | Shared machinery for `val_02`–`val_05` — loads a session's tongue keypoints, spouts and licks from the library's tables (`load_session`: `pose.parquet` masked with `signal.mask`), `filter_timestamps_refractory` (the library's pre-0.5.0 function), builds the pose-excursion and lickometer event tables (`build_event_tables`, CO only), scores excursions against the lickometer (`annotate_pose_events`), calibrates "contact-like" per session (`contact_reference`), labels candidates and their context, and reduces to one row per session (`summarize_sessions`). numpy/pandas only; the library is imported lazily |
| `fip_utils.py` | All FIP code (imported as `fu`). Data locations: `DATA_ROOT`, `CACHE_ROOT`, `FIG_ROOT`, `FIP_ASSET_SETS` and `fip_asset_roots` (first complete asset set: `DANE_bilateral`, else 3ch + 4ch). CSV-curated assets for `fip_10`–`fip_17`/`men_*` (was `fip_coupling.py`): `find_asset_root`, `inventory_pairs`, `choose_side`, `load_pairs`, `add_motion_energy` (keeps the pairs with a usable camera and puts z-scored DA, NE, ME on the `me_norm` scale (default `floor_sd`), ME onsets (from the z-scored trace) and lick events on the pair grid; `keep_raw` keeps raw ME), `normalise_me` / `ME_NORMS` / `ME_FLOOR_PCT` (`zscore`, `sd`, `floor_sd`; `men_03`), `trial_measures`, `fit_rpe_terms`, `residualize`, `event_design` / `task_events` (task-model event regressors, incl. trial-weighted Q_sum/RPE, `TASK_EVENTS`), `task_residuals`. Motion energy on the FIP clock from the aligned ME table: `load_me`, `me_sessions`, `motion_energy_to_session` (cut to the task ± 30 s), all with `roi=` for an ROI trace
(e.g. `"whiskerpad_box"` on `SideCameraRight`) instead of the whole frame, `me_rois`, `load_roi_masks`, `ME_ONSET_KW` (the one ME onset rule). Does *not* own the choice of FIP normalization — which `enrich_dfs` call a notebook runs stays visible in that notebook |
| `men_utils.py` | `men_*` loading: `inventory_sessions` (ME table × trial/event parquets), `load_sessions` (ME bin-averaged onto a 100 Hz session grid, lick events kept; `cameras` entries may be `"<camera>:<roi>"`, e.g. `"SideCameraRight:whiskerpad_box"`), `normalise` (`floor_sd`, the ME scale since 2026-10-22; `z`, `median`, `none`), `lick_clock_check` (lick-triggered ME peak lag per session and camera), `per_animal_timecourse`, `session_settings` (box, rig version, go-cue level and attenuation, camera settings, sex, age per session from the raw assets' JSON on S3; cached CSV) |
| `s3_utils.py` | Public-S3 reads over HTTPS for the ME scripts (standard library only): `urlopen` with retries, `download`, `fetch_cached`, `read_json`, `list_keys` |
| `cue_me_maps.py` | `men_04`'s per-pixel ME after the go cue (also a script for one session): `cue_maps` (go cues → `event_frame_ranges` on the ME table's corrected `harp_time` → `video_clips.cut_clips` from the S3 MP4 → mean \|frame difference\| per lag; must match `me_clean` at offset 0; cached `.npz`), `smooth_encoder_cycle` (removes the clips' 4-frame re-encoding cycle), `excess_maps`, `region_masks`, `highpass` / `highpass_peaks` (15 Hz zero-phase Butterworth), `band_power_map`, `draw_regions`; `load_frame_table` (any column, e.g. an ROI trace), `full_windows` (event windows inside the video), and for `men_06` `clip_band_maps` (per-block band power of \|frame difference\| per clip) and `clip_region_traces`. Needs the library ≥ v0.3.0 with `video-clips` plus PyAV |

`spatial_encoding.py` and `spatial_axes.py` are deliberately separate: *where* a statistic is
large and *in which direction* it changes are different questions with different inputs.

**Before writing a helper, look for one.** Check the libraries first (basic-analysis, data-utils,
Rachel's utils, `aind_hierarchical_bootstrap`, the video-analysis library, statsmodels), then
the modules above. If a near match exists, extend it with an optional argument instead of
copying it. Code needed by two or more notebooks goes in a module, not inline.

### Things worth knowing before editing

- **Cached intermediates:** exactly two are cached (`all_counts_df.parquet`,
  `filtered_ephys.pkl`), and the `eph_*` notebooks rebuild them via
  `ephys_utils.build_all_counts_df`. Results stay in memory; reader notebooks re-fit.
  `eph_11` (per-unit results) and `eph_12` (the exported spike trains, `data/for_local/eph_spikes/`) read their
  own Code Ocean exports.
- **Spike-count windows are load-bearing.** `eph_08`/`eph_09` use
  `count_window_s=(0.0, 0.5)`, `baseline_window_s=(-2.0, 0.0)`, matching the paper and the
  poster figure. Changing them silently breaks the replication — see `TODO.md`.
- **Finding video frames:** the `frame` column of `pose.parquet` / `kinematics.parquet`, and row `i`
  of the ME table, is frame `i` of the video, also when frames were dropped. Find frames from per-frame times
  (`video_clips.cut_event_clips` / `write_frames`, or `event_frame_ranges`), never as seconds into
  the MP4: after *n* dropped frames, session time + a constant offset lands *n*/fps late. Shifting
  between Harp-clock bases (session time, behavior time, spikes, FIP) by a constant is exact.
- **Positions are jaw-relative** (library ≥ 0.5.0): `start_*`, `end_*`, `extent_*` and the `extremes`
  columns (`x_max`, `y_at_x_max`, …) are measured from the session's jaw landmark (median of points with
  likelihood ≥ 0.9, `landmarks.parquet`); don't subtract a jaw again. `spout_l` is the animal's
  **right** spout (the bottom camera mirrors); `lick_side` is the animal's side. In the pre-0.5.0 table
  (`all_tongue_movements_04022026`), `endpoint_x/y` and `max_*_from_jaw` were absolute pixels and the jaw
  was the mean of all points. Old → new column map: the library's `KINEMATICS_PLAN.md`; what changed in
  meaning: `docs/kinematics_core_handoff.md` §2.
- **Movements without a trial:** `trial` is NA for movements that span a go cue (`spans_go_cue`), come
  before the first go cue or after the last trial; their lick columns (`cue_response`, …) still describe
  their first lick, so filter `trial.notna()` before merging on `trial` (pandas matches missing keys).
  `cue_response` / `rewarded` are False, not None, on movements without a lick.
- **QC "noise"** means confident misdetection of the wrong body part. Lickometer agreement,
  confidence, and duration are *not* valid noise filters — use cross-keypoint geometry and
  trajectory shape.

---

## Data

### Local test data
A subset of data is available locally for development and testing in:
`data/for_local/`

| File | Size | Contents |
|---|---|---|
| `all_tongue_movements_04022026.parquet` | 66.9 MB | Pre-0.5.0 pooled tongue movements (old column names), kept for comparison |
| `all_tongue_movements_v053.parquet`, `all_landmarks_v053.parquet` | — | Pooled movements and landmarks from the 0.5.3 batch (`build_all_tongue_movements.py`); copy here from Code Ocean scratch `all_tongue_movements/` for local `kin_*` runs |
| `features_combined_beh_all.pkl` | 2.9 MB | Combined behavioral features |
| `filtered_ephys.pkl` | 2.5 MB | Filtered electrophysiology data |
| `all_counts_df.parquet` | 2.7 MB | Count data |
| `eph_spikes/` (`spikes.parquet`, `sessions.parquet`, `filtered_ephys.pkl`) | 16 MB | Spike trains of the 92 filtered LC units on the session clock (`export_spikes_for_local.py`, 2026-12-01); `eph_12` reads them |
| `20250418_transformed_remesh_10_ccf25.obj` | 3.2 MB | CCF brain mesh (3D) |
| `new_core_mesh.obj` | 1.7 MB | Core brain mesh (3D) |

When testing code locally, use these files. Adjust paths accordingly:
- Local: `data/for_local/filename`
- Code Ocean: `/root/capsule/data/...`

### Code Ocean data (not available locally)
Primary reference file on Code Ocean:
`/root/capsule/data/LCrecordings_combined_units/combined_unit_tbl.pkl`

If code cannot run locally due to missing data, note the expected input schema
and write/edit the logic without executing it.

---

## Code style

- NumPy-style docstrings for new functions
- Add a short comment when adding new metrics or features
- Keep notebook cells modular — one logical step per cell
- Prefer explicit variable names over abbreviations

---

## Git workflow

- Commit frequently with descriptive messages before and after significant changes
- Format: `git commit -m "what changed and why"`
- After any agentic task, summarize what files were changed and why
- Record notable changes in `CHANGELOG.md` (newest first, dated `YYYY-MM-DD`); add a dated
  section at the top for new work

---

## When in doubt

Ask before making broad changes. Prefer targeted, minimal edits over restructuring.
This codebase runs on Code Ocean — local runnability is secondary to correctness.
