# DA/NE code review: issue ledger

Branch `remote/dane-r-review` (from `remote/dane-movement` at `6aa0e5b`), started 2026-12-16.
Matt and Claude review `code/dane/` module by module: foundation (`shared/`) first, then the stages
claim by claim, from the paper panels back to the code.

## How fixes are handled

| Tier | What | When |
|---|---|---|
| **A: safe** | Guards, docstrings, dead code: cannot change a stored number | Fixed as we go, one commit each on this branch, with a test showing the old behaviour and the new |
| **B: result-changing** | Anything that can move a number (windows, rules, exclusions, model terms) | Logged here with Matt's decision, **not fixed during the review**. Applied together at the end on `remote/dane-r-review-fixes`, then the stages are rerun into a separate folder and compared table by table with `scratch/dane/reorg/` (what moved, by how much) before merging |
| **C: outside `code/dane/`** | The same issue in the flat modules (`code/*.py`) or notebooks | Logged only; fixed on `wild` separately if Matt wants |

Status: `open` (found, not decided) · `decided` (Matt's call recorded) · `fixed <commit>` · `wontfix`.

## Modules reviewed

| Module | Date | Result |
|---|---|---|
| `shared/config.py` | 2026-12-16 | no issues; `MIN_SESSIONS` claim (38 of 40 sites) to check in `sites`/`selection` |
| `shared/signal.py` | 2026-12-16 | lag convention verified; code matches flat `signal_utils`; issues S-1..S-3 |
| `shared/motion_energy.py`, `shared/fip_sessions.py` | 2026-12-16 | checked on all 296 DANE_bilateral sessions (scratchpad `check_fip_me.py`): session clock zero = first go cue in 296/296, Harp − session offset constant (SD < 7 ns); no NaN in `data`; licks on the same clock (late first licks = no responses recorded). Issues F-1..F-3, M-1 |
| `shared/sites.py`, `shared/pairs.py`, `shared/selection.py` | 2026-12-17 | on DANE_bilateral (296 sessions, 15 animals, 5 channels, all mapped): site rule keeps 38 of 40 sites (PL 12 / latNAcc 24 / medNAcc 2), the config's claim holds; with only ME sessions counting, 36 (PL 10 sites, 9 animals). Pair rule: 10 animals, 127 sessions (ME sessions only: 9 animals, 104). The RPE-fit filter (`group_col`) is used only by the old `psth_by_subject_and_group`. Issues P-1, P-2, G-1 |
| `shared/trial_table.py` | 2026-12-17 | stored table (`scratch/dane/s4/trial_table`, v2): 143,839 trials, 296 sessions, 132,257 kept. Choice coding: the choice lick's spout matches `animal_response` (0 left) in 19,779 of 19,780 sampled trials; `kept` holds none of stage 6's reward-before-choice / unusable-outcome trials; outcome = choice lick within 1.1 ms except 14 kept trials (outcome up to 0.43 s later). Issues T-1, T-2 |
| `shared/trial_model.py`, `shared/stage4_trials.py`, `shared/switch.py` | 2026-12-17 | outcome model `y ~ 1 + rewarded + X·rewarded + X·(1 − rewarded)` and the four baseline conventions read correctly; `decompose` is the exact omitted-variable identity; `summarise` is session → site → mouse with Wilcoxon over mice; `add_trial_frac` / `add_reward_lags` are called only on the one-row-per-trial table, before filters (both callers). Stage 6's copy of stage 4's trial set (`precue_state.s4_trial_set`) uses the same rules and thresholds (min cell 20, RPE SD 0.05). Issues H-1, SW-1; F-3 extended |

## Issues

| ID | Module | Tier | Issue | Effect on stored results | Decision | Status |
|---|---|---|---|---|---|---|
| S-1 | `signal.rank_corr_shift_null` | A | NaN in either input gives r = NaN and p = 1/(n_shift+1), the smallest p possible | none: all 4 callers (stage 6) drop NaNs first; 0 of 13 stored r/p tables in `reorg/` have NaN r | raise on non-finite input (Matt 2026-12-16) | fixed `b310adc` |
| S-2 | `signal.window_mean_grid` | B | no minimum coverage: a window with 1 finite sample of 10 returns that sample | none: the DA/NE grid has no NaN (gaps are interpolated, F-1) and empty ME bins are filled (M-1), so a window is only short at the grid edges | no change (2026-12-16) | closed |
| S-3 | `signal.threshold_onsets` | A or B | refractory is measured from the previous *crossing*, not the previous reported onset: crossings every 0.3 s for 3 s give one onset (per-bout rule). Docstring says "minimum spacing" | none (docstring only) | keep the bout rule, fix the docstring (Matt 2026-12-16) | fixed (docstring) |
| S-1c | flat `code/signal_utils.py` | C | same as S-1; `eph_10` calls it in places without an explicit NaN mask (cells near lines 788, 951 of the notebook JSON) | not checked | open | open |
| C-1 | `config.channels_in` | A | unused | none | remove? | open |
| F-1 | `fip_sessions._read_one` | B | FIP timestamp gaps are bridged by `np.interp`: a straight line from the last sample before the gap to the first after | 3 sessions: 808057_2025-09-17 (452 s gap, 2311–2763 s), 818585_2026-02-04 (99 s), 809491_2025-10-20 (74 s). 13 stage-6 trials have a pre-cue level read off the line (6 / 3 / 4); the continuous analyses (stages 2–3) see two straight lines, i.e. a shared slow trend, for those minutes | open | open |
| F-2 | `fip_sessions._grid` | note | FIP ends before the last go cue in 3 sessions (818585_2026-02-03 by 1482 s, 816212_2025-12-05 by 957 s, 808057_2025-09-09 by 299 s); otherwise the grid ends ~1 s before the last cue | handled correctly: windows past the grid are NaN and those trials drop out; to show in the n tables | no change | noted |
| F-3 | `fip_sessions.load_sessions` cache | A | the cache key holds the settings passed in but not the module constants (`ME_ONSET_KW`, `ME_TASK_PAD_S`, `ME_FLOOR_PCT`) or the video-screen CSV, so changing one of those reuses a stale cache | none now (constants unchanged since the caches were built — to confirm per cache); fixing it forces one cache rebuild. Same for `stage4_trials.load_records`, which loads `s.records_cache` with no key check | open | open |
| M-1 | `motion_energy.me_on_grid` | B | empty ME bins are filled with the session mean on the ME scale, a constant | 1 session: 818580_2025-11-17, bottom video starts 148 s after the first go cue, so the first 2,990 bins (150 s, ~18 trials) carry a constant ME (pre-cue ME, ME regressors); onsets there are correctly absent | open | open |
| P-1 | `pairs` vs `sites` | B (decision) | two inclusion thresholds: a site needs 5 sessions (`MIN_SESSIONS`), a pair animal 3 same-side sessions (`PAIR_MIN_SESSIONS`, every stage) | 809491 (3 pair sessions) is in every DA–NE pair analysis but its `latNAcc(L)-DA` site is dropped from the per-site analyses (3 sessions). 816214 (5 R pairs) passes both. Ties go to L: 815334 has 6 L and 6 R pair sessions, R unused | open | open |
| P-2 | `sites.select_sites_with_me(need_me=…)` | B (decision) | stages differ in whether only ME sessions count for a site: stages 1–4 `need_me=True` (36 sites), stage 6 `need_me=False` (38 sites) | the NE site set differs between stages: 815334's two PL sites (4 ME sessions each) are in stage 6 only, so PL is 10 sites / 9 animals in stages 1–4 and 12 / 10 in stage 6; plus 809491's DA site in stages 1–4 has 2 of its 3 sessions with ME (dropped either way) | open | open |
| G-1 | `selection.build_site_inventory` | A | a channel missing from `REGION_MAP` is kept as a site with region NaN (only a warning) | none: the asset has only the 5 mapped channels | raise instead? | open |
| T-1 | `trial_table.build` | A | docstring said the defaults build the 2026-12-07 table; they build version 2 | none | fix the docstring | fixed (docstring) |
| T-2 | `trial_table.data_driven_windows` (`data_A`) | B (decision) | the data-driven outcome window is chosen on the same data's rewarded − unrewarded difference (circular, as its docstring says) | used only as a sensitivity window: stage 4 `outcome_coding` `sens_windows`, and the old `lick_matched_outcome`, `reward_history_movement`. Not a primary window. A test of rewarded vs unrewarded inside it is biased toward a difference | open | open |
| H-1 | `trial_model.add_reward_lags` | B (decision) | the reward-history regressors code auto-water trials as unrewarded (`rewarded` = earned reward), though the mouse got water | 1,161 auto-water trials; 4,819 of 132,257 kept trials (3.6 %) have one at lags 2–6 (lag 1 never: the trial after auto water is excluded). Affects the history kernels (stage 4, M-8) | open | open |
| SW-1 | `switch.switch_history` | B (minor) | in a session's first 2–3 responses, a switch is labelled `switch_other` when the sides chosen before it are unknown; `run` starts at 2 for a stay on the second response | at most 2 trials per session; only the I-9 switch-back rows | set NaN where the history is unknown? | open |
