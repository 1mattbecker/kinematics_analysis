# Work in progress, 2026-12-14: figures for the RPE-section mock-up and the reward-tail deck

Exploratory figure scripts, kept together here for review. They do **not** yet follow `code/dane/README.md`'s rules
(analysis inside figure scripts, figure scripts importing analysis files, no manifest). `REFACTOR_PLAN.md` proposes
where each piece goes. Nothing here is imported by the stage modules.

Two working decks (claude.ai artifacts, private to Matt) use these figures:

- **RPE section mock-up**: https://claude.ai/artifact/XBAAcMcWAmuVVUEcfGtMrr (5 slides; a candidate replacement for
  slides 18–22 of the main deck)
- **Pre-cue DA, movement and the reward tail**: https://claude.ai/artifact/4273ATxcdPzfnUg9tNXEU2 (22 slides)

## Running

From `code/dane`, with the stage outputs in `/root/capsule/scratch/dane/reorg/` (stage 4 `outcome_coding/`, stage 6
`precue_state/`) and M-9's record cache `/root/capsule/scratch/dane/m9/cache/records.pkl`:

```
python -m fig.wip_2026_12_14.rpe_rachel_psth            # reads every session; --from-csv redraws from its CSVs
python -m fig.wip_2026_12_14.fig_rpe_mock               # needs rpe_rachel_psth's outputs
python -m fig.wip_2026_12_14.rpe_psth                   # --from-csv redraws
python -m fig.wip_2026_12_14.fig_deck_rpe
python -m fig.wip_2026_12_14.fig_tail_deck              # ~30 s; also runs tail_movement_control
python -m fig.wip_2026_12_14.fig_tail_howto
```

All six ran from this folder on 2026-12-14 (`python -W ignore`; `rpe_rachel_psth` and `rpe_psth` with `--from-csv`); `fig_tail_deck` reproduced the numbers on the slides.

## Files

| Script | What it computes or draws | Writes (under `scratch/dane/`) | Used on |
|---|---|---|---|
| `rpe_rachel_psth.py` | Rachel's PSTH recipe (`psth_by_subject_and_group` / `enrich_df_trials`) on stage 4's trials: six fixed `RPE_earned` bins, choice-aligned −1 to 4 s, raw and minus the 1 s before the go cue, pre-cue level by bin; ≥ 5 trials per session × bin; site means | `rpe_rachel/` (traces, precue, counts CSVs; per-session traces pickle; 3 × 3 figure) | RPE mock slides 2–3 |
| `fig_rpe_mock.py` | m1 RPE vs Q with the six bins; m2 NE and m3 DA PSTH rows; m4 RPE slope per mouse under three baselines (from stage 6 `s5_tc_mouse.csv`) | `rpe_mock/` | RPE mock slides 1–4 |
| `rpe_psth.py` | Stage 4 trial-set PSTHs by within-outcome RPE thirds, outcome- and go-cue-aligned, raw and baselined; go-cue traces with the ITI movement-kernel prediction subtracted (`kernel_cue`) | `rpe_psth/` | Earlier draft only |
| `fig_deck_rpe.py` | Three first-draft RPE figures (go-cue PSTH, prediction vs residual, slopes with and without the ITI movement model) | `rpe_section/` | Superseded by the mock; delete in the refactor |
| `fig_tail_deck.py` | Tail deck figures t0–t12 (below) | `tail_deck/` | Tail deck |
| `tail_movement_control.py` | New analysis: Q slope of pre-cue DA and NE under no covariates, movement covariates (pre-cue ME, log time since the last lick, licks since the previous choice), the held-out tail, tail + movement; per site × session OLS with trial fraction; session → site → mouse, Wilcoxon | `tail_deck/movement_control_{mouse,summary}.csv` | Tail deck slide 20 |
| `fig_tail_howto.py` | How the tail model works, on one trial of the example session: h1 the trial's history, h2 tent basis and the mouse's kernels, h3 contributions summed, h4 design matrix | `tail_deck/h1–h4` | Tail deck slides 6–9 |

### Tail deck: slide → figure

| Slide | Figure | Function |
|---|---|---|
| 2 licking and movement after a reward | `t0_post_outcome.png` | `t0_post_outcome` |
| 3 go-cue DA and NE by Q tercile | `t_psth_q.png` | `psth_by_q`, `fig_psth_by_q` |
| 4 pre-cue level by Q | `t1_precue_by_q.png` | `t1` |
| 5 the model, one session | `t4_example.png` | `t4` |
| 6–9 how the model works | `h1`–`h4` | `fig_tail_howto` |
| 10 kernels | `t3_kernels.png` | `t3` |
| 11 what the tail is | `t12_tail_summary.png` | `fig_tail_summary` |
| 12 streaks, held out | `t5_streaks.png` | `t5` |
| 13 one session, trial by trial | `t4b_trials.png` | `t4b` |
| 14 by Q bin | `t6_q_bins.png` | `t6` |
| 15 time since reward × Q | `t7_time_by_q.png` | `t7` |
| 16 calibration | `t8_calibration.png` | `t8` |
| 17 variance explained | `t9_variance.png` | `t9`, `variance_table` |
| 18 Q slope with controls | `t10_slopes.png` | `t10` (stage 6 `s5_slope_mouse.csv`) |
| 19 licks and ME as events | `t2_lick_kernels.png` | `t2` (stage 6 `ev_kernels_per_mouse.csv`) |
| 20 movement control of the value slope | `t11_movement_control.png` | `fig_movement_control` |

## Known issues for the reviewer

- **New results not yet in the results docs.** `tail_movement_control` (movement covariates vs the value slope),
  the go-cue PSTH by Q, the variance table and the post-outcome lick/ME traces are new; stage 6's document does not
  have them yet. The rest re-plots stage 4 and stage 6 outputs.
- **In-sample fits.** `variance_table` and `tail_movement_control` fit Q and the tail with free gains per site ×
  session (in sample). The tail itself is held out (stage 6, 5 folds by session).
- **Hard-coded scale values.** `fig_tail_deck.CUE_PEAK` (2.45) and `REWARD_PEAK` (2.91) are copied from the go-cue
  PSTH and `rpe_rachel_psth`'s traces; they should be read from those outputs.
- **Display offsets.** `t4` and `fig_tail_howto` draw the tail with the mouse's all-session kernels plus a
  per-session display offset (mean observed − mean tail) standing in for the model's intercept and trend.
- **Example session** is picked automatically (`example_session`: 75th percentile of within-session r among
  sessions with ≥ 250 trials and Q SD ≥ 0.25).
- **`fig_rpe_mock.m3`'s annotation** "pre-cue offset still ~half its size" is wrong for rewarded trials (stage 6's
  tail predicts little decay there); to be fixed.
- **Two-exponential fit** in `fig_tail_summary` is to the mouse-mean kernel; its fast τ (2.6 s) extrapolates below
  5 s, where the model has no data. Stage 6's single exponential (τ 6.6 s) is the number quoted elsewhere.
- **`fig_deck_rpe.py`** is superseded.
