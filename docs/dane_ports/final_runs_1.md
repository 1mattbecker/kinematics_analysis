# Final runs 1: M-2, M-4, M-5 on `DANE_bilateral` + `fip_motion_energy_aligned`

_2026-12-05, branch `remote/dane-final-runs-1` (off `origin/remote/dane-movement`)._

## Status (paused)

Paused at Matt's request. No process of this task is running.

**Done**

- M-4 parallelised (`code/dane/analysis/signal_correlation.py`): `n_jobs` on `compute_da_ne`,
  `compute_pairs`, `run`, `main` and `--n-jobs` on the command line. All shifts are drawn first from
  the one generator in the serial order (per session: cross-correlation shifts, then coherence shifts;
  section 1 for all sessions, then section 2), via the module's `_shifts`; each session then runs in a
  joblib worker with a `_Replay` object that hands the fits those pre-drawn arrays (it checks size and
  bounds). The helper definitions (`norm_xcorr`, `circular_xcorr`, `xcorr_shift_null`,
  `coherence_shift_null`, `_shifts`, ...) and the imports are untouched. Default `n_jobs=1`.
  Note for the merge with the helper move to `shared/signal.py`: the new code calls `_shifts` by name.
- Identity check, **first half only**: the baseline (code before the change, n_jobs=1) on the 3ch check
  input (`DANE_3channels_curated`, `--notebook-window`, as in the M-4 port report) finished in 1086 s
  (single core, machine shared). Its tables are kept in
  `/root/capsule/scratch/dane/final_runs_1_m4check/before_njobs1/`.
- Final runs, all finished, module defaults (pair rule, stored-row window, seed 0), threads = 1:

  | module | command (from `code/dane/`) | run time | outputs |
  |---|---|---|---|
  | M-2 | `python -m analysis.movement_responses --data-dir /root/capsule/data/DANE_bilateral/ --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane/final` | 65 s | `/root/capsule/scratch/dane/final/movement_responses_pairs/` |
  | M-5 | `python -m analysis.transients` (same arguments) | 96 s | `/root/capsule/scratch/dane/final/transients/` |
  | M-4 | `python -m analysis.signal_correlation` (same arguments) `--n-jobs 5` | 805 s | `/root/capsule/scratch/dane/final/signal_correlation/` |

  Logs: `/root/capsule/scratch/dane/final/logs/`. Scratch: `final/` 14 MB (7.3 MB of it M-5's
  `large_transients.parquet`), `final_runs_1_m4check/` 2.8 MB.
  M-4 ran with 5 workers (not 6) because the 1-worker baseline was still running beside it.
- Comparison script for the identity check: `docs/dane_ports/final_runs_1_m4_identity.py`
  (max |diff| per CSV table, NaN pattern, text columns).

**Verified so far**

- n at every filter (same for all three modules): session table 296 sessions / 15 animals → same-side
  DA+NE pairs 134 / 10 → one side per animal, ≥ 3 sessions 127 / 10 → usable bottom-camera ME 106 / 10
  (20 refused by the video screen, 1 without a row in the ME table). Sessions per animal (ME):
  800886 10 (9), 809487 13 (12), 809491 3 (2), 815334 6 (4), 816212 18 (11), 816214 5 (5),
  818585 18 (17), 818586 22 (21), 820688 19 (14), 820691 13 (11).
- M-2 and M-5 figures looked at; M-2 and M-5 headline tables read (in their `numbers.csv`). M-4's
  numbers and figures not yet read.

**Not done (next steps)**

1. Run the "after" half of the identity check: from `code/dane/`, with threads = 1,
   `python -m analysis.signal_correlation --data-dir /root/capsule/data/DANE_3channels_curated --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir <dir> --notebook-window --n-jobs 6`
   (~4 min), then `python docs/dane_ports/final_runs_1_m4_identity.py /root/capsule/scratch/dane/final_runs_1_m4check/before_njobs1 <dir>/signal_correlation`.
   Expect max |diff| 0 in every table. If not 0, the final M-4 run must be redone.
2. Read M-4's final `numbers.csv`, `animals_*.csv`, `counts.csv` and its 5 figures.
3. Write the full report here: the M-4 change, timing (baseline 1086 s single core for 36 sessions;
   final 805 s with 5 workers for 127 sessions), identity table; per module the command, run time,
   n table, headline numbers next to the 3-mouse check and the notebook's 9-mouse values (port
   reports), figures, alternative explanations, surprises; "Choices I made".
4. Commit the report (and keep the comparison script), push `remote/dane-final-runs-1`; delete
   `final_runs_1_m4check/` once the check is recorded.

**Noted so far (to go into the report)**

- `DANE_bilateral` gives the 3ch animals more sessions than the 3ch check asset (800886 10 vs 5,
  818585 18 vs 8), and adds 820688 / 820691; 808054 is absent and 809491 has 3 sessions.
- M-2: all 17 rows keep sign and significance of the notebook's table except DA uninstructed lick bout
  (n.s. in both). DA movement-without-lick is back to p = 0.037 (9/10), notebook 0.039 (8/9).
  NE movement-without-lick 0.373 (notebook 0.525); its NE and ME traces sit high before onset
  (baseline −1 to −0.2 s already elevated).
- M-5: 816214's NE rate (9.4/min) is a third of the others' and its DA chance-solo fraction 0.71;
  816212 has 2 of 18 sessions with DA→NE coupling p ≥ 0.05 (min −0.09). The solo-DA ME trace has a
  bump at about −0.8 s and a dip just before 0; the NE trace around solo DA peaks dips at 0 by
  construction (no NE partner within ±0.5 s). The schematic window is [2256, 2276] s on the stored grid,
  [2272, 2292] in the 3ch check on the notebook grid (not yet checked why).
