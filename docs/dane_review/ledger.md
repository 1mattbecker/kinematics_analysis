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
| `shared/motion_energy.py`, `shared/fip_sessions.py` | 2026-12-16 | checked on all 296 DANE_bilateral sessions (scratchpad `check_fip_me.py`): session clock zero = first go cue in 296/296, Harp − session offset constant (SD < 7 ns); no NaN in `data`; licks on the same clock (late first licks = no responses recorded). Issues F-1..F-4, M-1 |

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
| F-3 | `fip_sessions.load_sessions` cache | A | the cache key holds the settings passed in but not the module constants (`ME_ONSET_KW`, `ME_TASK_PAD_S`, `ME_FLOOR_PCT`) or the video-screen CSV, so changing one of those reuses a stale cache | none now (constants unchanged since the caches were built — to confirm per cache); fixing it forces one cache rebuild | open | open |
| M-1 | `motion_energy.me_on_grid` | B | empty ME bins are filled with the session mean on the ME scale, a constant | 1 session: 818580_2025-11-17, bottom video starts 148 s after the first go cue, so the first 2,990 bins (150 s, ~18 trials) carry a constant ME (pre-cue ME, ME regressors); onsets there are correctly absent | open | open |
