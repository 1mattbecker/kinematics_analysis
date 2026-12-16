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
| `shared/signal.py` | 2026-12-16 | lag convention verified; code matches flat `signal_utils`; issues S-1..S-4 |

## Issues

| ID | Module | Tier | Issue | Effect on stored results | Decision | Status |
|---|---|---|---|---|---|---|
| S-1 | `signal.rank_corr_shift_null` | A | NaN in either input gives r = NaN and p = 1/(n_shift+1), the smallest p possible | none: all 4 callers (stage 6) drop NaNs first; 0 of 13 stored r/p tables in `reorg/` have NaN r | raise on non-finite input (Matt 2026-12-16) | fixed `b310adc` |
| S-2 | `signal.window_mean_grid` | B | no minimum coverage: a window with 1 finite sample of 10 returns that sample | depends on whether the grids have NaN gaps; check in `motion_energy` / `fip_sessions` | wait for those modules; Matt doubts it matters (2026-12-16) | open |
| S-3 | `signal.threshold_onsets` | A or B | refractory is measured from the previous *crossing*, not the previous reported onset: crossings every 0.3 s for 3 s give one onset (per-bout rule). Docstring says "minimum spacing" | none (docstring only) | keep the bout rule, fix the docstring (Matt 2026-12-16) | fixed (docstring) |
| S-1c | flat `code/signal_utils.py` | C | same as S-1; `eph_10` calls it in places without an explicit NaN mask (cells near lines 788, 951 of the notebook JSON) | not checked | open | open |
| C-1 | `config.channels_in` | A | unused | none | remove? | open |
| S-4 | `signal.peri_event_grid` | note | not censored at neighbouring events (only `me_task` / stage 1's ME trial traces pass `censor_after`) | none for cue- and outcome-aligned windows: in the stage 6 trial table (296 sessions, 143,839 trials) go cues are >= 5.2 s apart (1st percentile 5.2 s, median 7.8 s), so −2…+3 s never reaches the next or previous cue. Between-trial events (lick bouts, ME onsets) to be checked where they are chosen (stage 1 `movement_contexts`) | no change | noted |
