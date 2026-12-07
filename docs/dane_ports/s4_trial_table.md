# S-4 per-trial table (`code/dane/shared/trial_table.py`)

Built 2026-12-07 on `DANE_bilateral` + ME asset `fa56230e`, decisions in `docs/dane_movement_plan.md` (S-4 row).
Build: `python -m shared.trial_table OUT_DIR N_JOBS` from `code/dane` (50 s on 10 workers). Output in
`scratch/dane/s4/trial_table/`: `trials.parquet`, `signals.parquet`, `windows.csv`, `traces.pkl`, `counts.csv`,
`settings.json`. Every trial of every session is a row; nothing is dropped; modules filter on `kept` and the site rule.

## Counts

| | N | mice |
|---|---|---|
| sessions | 296 | 15 |
| with bottom-camera ME / side-camera ME | 258 / 231 | 15 / 14 |
| trials | 143,839 | |
| responded | 134,512 | |
| auto water / trial after auto water | 1,161 / 1,094 | |
| kept (rewarded / unrewarded) | 132,257 (62,024 / 70,233) | |
| kept without `RPE_earned` | 4,222 | |
| kept with an ME onset between go cue and choice (`rt_me`) | 8,758 | |
| signal rows (trial x signal) | 672,173 | |
| sites in the table (no session minimum): PL / latNAcc / medNAcc | 13 / 25 / 2 | 10 / 15 / 2 |

## Method-A windows (s from the outcome)

| group | window | peak |
|---|---|---|
| PL (NE) | 0.40-3.00 | 1.50 |
| latNAcc (DA) | 0.25-1.10 | 0.45 |
| medNAcc (DA) | 0.30-1.45 | 0.60 |
| ME bottom | 0.35-2.70 | 1.10 |
| ME side | 0.25-3.10 | 1.45 |
| ME whisker pad | 0.40-3.00 | 1.25 |

Chosen on every site in the table (no five-session minimum), all sessions, kept trials. Circular until S-4b.

## Check (`s4_table_check.py`, `s4_table_check.csv`)

1. On step 1's 258 sessions: sessions, trials, responded, auto water, after auto water and kept identical; RT, last
   lick and time to next cue identical. Lick counts differ on 40 trials (34 sessions): there the choice lick comes
   1-4 ms *before* the recorded go cue (negative `rt`); step 1 dropped licks before the go cue, the table counts the
   choice lick. The table is the intended behaviour.
2. Raw early / late / full window values identical to step 2 on all 364,405 trial x signal rows.
3. `rachel_0.33_1.5_bs` against the asset's `avg_data_z_norm_<ch>_0.33_1.5_choice`: median r 0.999 over 662
   site-sessions (5th percentile 0.997); without baseline subtraction 0.90. Her column is baseline-subtracted the
   same way; it differs only in scale.
4. `choice` 0 = left, 1 = right: the choice lick is on that side on 99.999% of responded trials.

## Notes

- `rt_me` (first bottom-camera ME onset between go cue and choice) exists on only 8,758 of 132,257 kept trials (7%):
  the onset rule needs a rise from quiet, and the mouse is usually already moving at the cue. Where it exists:
  median 0.12 s after the cue (quartiles 0.05-0.20 s), 16% under 30 ms (the cue-evoked jump of `men_04`). Too sparse
  to be the movement RT as it stands.
- `shared/motion_energy.py`: `load_me` and `motion_energy_to_session` gain `roi=None` (the whisker-pad trace).
