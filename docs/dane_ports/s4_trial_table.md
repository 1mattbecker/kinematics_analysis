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
| kept with bottom-camera ME | 115,123 | |
| ... with an ME onset between go cue and choice (`rt_me`; not for use) | 8,582 (7.5%) | |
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

- `rt_me` (first bottom-camera ME onset between go cue and choice) exists on 8,582 of the 115,123 kept trials with
  bottom-camera ME (7.5%; the first build's counts row said 8,758, which counted all trials). Why: ME steps up ~12 ms
  after the go cue (whiskers, snout, paw) and plateaus until the lick, but the step rarely reaches 2.5 session SDs
  for 30 ms (`docs/dane_ports/s4_rtme_why.md`). Not for use as an RT.
- `shared/motion_energy.py`: `load_me` and `motion_energy_to_session` gain `roi=None` (the whisker-pad trace).

## Version 2 (2026-12-09, M-7 step 3b; `scratch/dane/s4/trial_table_v2/`)

Decided by Matt 2026-12-09: a refractory filter on the lick times and lick counts per outcome window.
Build: `python -m shared.trial_table /root/capsule/scratch/dane/s4/trial_table_v2 10 --refractory 0.04 --window-licks`
(about 1 min). The defaults (`refractory_s=None`, `window_licks=False`) still build the 2026-12-07 table; checked
identical on 5 sessions.

- **Refractory filter, 40 ms, both spouts together** (`refractory_mask`). A lick is dropped when it follows the last
  kept lick, on either spout, by < 40 ms. Choice licks are always kept (`choice_licks`; the rule never fired). The
  threshold comes from the ILI distribution (`docs/dane_ports/m7_step3b_licks.md`). It removes 19,969 of 1,213,122
  licks (1.65%; per mouse 0.5–4.3%; every session loses some). It changes only the lick measures: every other trial
  column and `signals.parquet` are identical to version 1.
- **Per-window lick counts.** `licks_<window>` for every fixed window, and `licks_data_A_<group>` for each method-A
  window (group = PL, latNAcc, medNAcc, ME_bottom, ME_side, ME_whiskerpad). Licks are counted from the choice lick,
  start inclusive, end exclusive, cut at the next go cue. `licks_full_0_2` equals `licks_0_2s` on every kept trial.
- `licks.csv`: licks per session before and after the filter. `settings.json` records both options.
- **To switch the default cache:** point `rpe_coding.TABLE_DIR` (and any other reader of
  `scratch/dane/s4/trial_table`) to `trial_table.TABLE_DIR_V2`, or rebuild version 2 into the old folder.
