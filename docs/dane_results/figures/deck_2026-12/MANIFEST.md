# Deck figures, 2026-12: relabelled for an outside audience

Made by `code/dane/fig/fig_deck_2026_12.py` (run from `code/dane`: `python -m fig.fig_deck_2026_12 [slides]`).

This is a presentation pass only. Each figure is drawn by its stage module's own plot function from the stored stage
outputs in `scratch/dane/reorg/<stage>/`, so data, selection and numbers are those of the results. The script then
changes only the presentation:
- relabels text in plain words, keeping the field's usual terms (ITI, SD, SEM, n.s., Q);
- applies the house style:
  - Arial, rendered here as Liberation Sans, which has the same metrics; the SVGs name Arial;
  - DA #1f4e9c, NE #d95f02, ME #404040, rewarded #B87F00, unrewarded #7A7A7A;
  - no top or right spines;
  - text at least 10 pt at 11 in wide;
- keeps the panels the slide shows, as its own figure instead of a cropped picture.

Each figure is saved as PNG (300 dpi) and SVG.

`numbers_check.csv` compares the printed numbers, not tick labels, on each figure with those on the figure the module
draws. No figure prints a number the module figure lacks. Slides 19 and 28 have no module figure; they were made for
the deck by `scratch/dane/deck/deck_figures.py`, and this script repeats that code on the same inputs.

The ME unit is "SD above session floor" throughout: max(0, ME − 1st percentile) / SD, per session.

| Slide | File | Script and function | What changed | Caption |
|---|---|---|---|---|
| 6 | `slide06_example_session` | `s06` → `signals_overview.plot_example` | Channel codes in the y labels replaced by DA / NE / ME. Session ID removed from the title. ME unit. House colours. Text at least 10 pt | One minute of one session: DA, NE and movement, with licks, outcomes and go cues |
| 7 | `slide07_task_traces_by_outcome` | `s07` → `signals_overview.plot_task_traces` | "kept trials" removed from the title. "n=" → "mice". ME unit. House colours | DA, NE and movement around the go cue and the choice, rewarded vs unrewarded trials (mean ± SEM over mice) |
| 8 | `slide08_task_vs_between_trial_traces` | `s08` → `signals_overview.plot_movement_contexts` (top two rows) | Deck crop redrawn as its own figure. "inter-trial" → "ITI"; "ME onset" → "movement onset". Number of mice in the panel titles; one legend per row. y range extended upwards for the legend and still shared between rows. ME unit. House colours | DA, NE and movement at go cues (by outcome) and at ITI events: lick bouts, and movement onsets with and without licking |
| 9 | `slide09_task_vs_between_trial_responses` | `s09` → `signals_overview.plot_movement_contexts` (bottom row) | Deck crop redrawn as its own figure. The response definition in one line above the panels. Tick labels in words. ME unit. House colours. A little taller than the crop | Response per mouse for each kind of event: DA responds at task events but not to ITI movement; NE and movement respond to all of them |
| 11 | `slide11_correlation_example_session` | `s11` → `signal_relations.fig_correlation` (example panel) | Deck crop redrawn as its own figure. Session ID removed. Trace names moved off the traces. Text at least 10 pt | One session's DA, NE, movement and lick rate, with lick bouts shaded |
| 12 | `slide12_correlation_coherence` | `s12` → `signal_relations.plot_xcorr`, `plot_coherence`, `plot_coherence_bands`, `plot_r0` on the stored tables | New layout (2026-12-14): example mouse (800886, mean of its sessions) and mean ± SEM over mice for cross-correlation and coherence; summary: zero-lag r over the whole session, coherence above shift null by band, zero-lag r outside lick bouts. DA–NE, DA–ME, NE–ME only: lick-rate pairs and the inside-bout column dropped. The pooled shift null is drawn on the mean coherence only. |
| 14 | `slide14_encoding_model_example` | `s14` → `encoding_model.plot_example` | Session and channel ID title removed. Legend and axis labels in words ("ME part" → "movement part"). Text at least 10 pt | A model of task events, licks and movement fitted to NE in one session, and the part of the fit each group gives |
| 15 | `slide15_variance_explained` | `s15` → `encoding_model.plot_variance` | "added last" → "unique" (the variance only that group explains). "ME" → "movement". y label "variance explained (cross-validated R²)". Region codes removed from titles. Slightly taller | How much of DA and NE each group explains alone and uniquely: NE is mostly movement; DA is mostly task events and licks |
| 16 | `slide16_covariance_by_entry_order` | `s16` → `encoding_model.plot_covariance` | E / L / M → task events / licks / movement. Entry order written out in the titles. "residual" → "not explained". Slightly taller | The DA–NE covariance, split into the part each group of events explains, entering the groups in two orders |
| 17 | `slide17_between_trial_model_offset` | `s17` → `encoding_model.plot_kernel_fit_sets` (middle column) | Deck crop redrawn as its own figure. Fit-set names → the time windows they stand for. y label and legend in words. Title removed | Signal left after subtracting a movement model fitted in the ITI, for four choices of the fitting time: DA stays above the prediction in the task, NE barely does |
| 19 | `slide19_example_session_trials_by_rpe` | `s19` (port of the deck's `deck_figures.py` code) | Session ID removed from the title. Colour bars named. Slope unit moved into a panel title. RPE in words. House colours | Every trial of one session, aligned to the outcome and sorted by RPE, and the 0–2 s level against RPE |
| 20 | `slide20_rpe_by_third` | `s20` → `outcome_coding.plot_raw` | Title with the section number removed. Each signal's own unit on its y label. "tercile" → "third". House colours | Pre-cue, post-outcome and change, by RPE third within outcome (mean ± SEM over mice) |
| 21 | `slide21_rpe_slope_movement_controls` | `s21` → `outcome_coding.PLOTS["fig4_methods"]` | Title removed (section number, "nuisance trial_frac"). Panel titles and legend in words: each control described by what it does. y label added. Bar labels ("mice positive / mice", stars) on one line, upright, 10 pt. Legend below the panels. Method colours unchanged | RPE slopes with each way of controlling for movement: NE's positive slope on rewarded trials and DA's on unrewarded changes survive every control |
| 22 | `slide22_rpe_slope_timecourse_rt03` | `s22` → `outcome_coding.PLOTS["fig5c_timecourse_rt03"]` (left two columns) | Deck crop redrawn as its own figure. "nuisance trial_frac" → "controlled for position in session". y label in words. Title rewritten. One legend below | RPE slope at each moment around the go cue and the outcome, trials with RT > 0.3 s |
| 24 | `slide24a_da_ne_one_mouse`, `slide24b_da_ne_r_per_session` | `s24a`, `s24b` → `trial_coupling.plot_raw` (two panels) | Two deck crops, each redrawn as its own figure. Mouse and session IDs removed from the titles. Legend text and axis labels in words. House colours | Trial-by-trial DA vs NE change in one session; DA–NE r in every session, by mouse |
| 25 | `slide25_da_ne_r_three_measures` | `s25` → `trial_coupling.plot_triple` (left panel) | Deck crop redrawn as its own figure. "the triple" and "partialled" in words. House colours | DA–NE correlation within outcome for pre-cue levels, post-outcome levels, changes, and post-outcome adjusted for its own pre-cue level |
| 26 | `slide26_da_ne_r_with_controls` | `s26` → `trial_coupling.plot_removal` (top-left panel) | Deck crop redrawn as its own figure. Title and control names in words. House colours | DA–NE correlation of the change before (open) and after (filled) removing each control: movement (most on rewarded trials) and licks lower it |
| 28 | `slide28_example_session_precue_tail` | `s28` (port of the deck's `deck_figures.py` code) | Session ID and region code removed from the title. The predicted reward tail explained in the legend. House colours | One session's pre-cue DA, trial by trial, with the reward tail predicted from other sessions, and against the time since the last reward |
| 29 | `slide29_precue_by_previous_outcome` | `s29` → `precue_state.PLOTS["fig1_raw"]` | Title removed. Region codes removed from panel titles. ME panel given its own unit (it said z). House colours | Pre-cue level by time since the previous outcome, after reward vs no reward |
| 30 | `slide30_reward_tail_kernels` | `s30` → `precue_state.PLOTS["fig2_kernels"]` | Title removed. Region codes removed from panel titles. ME unit in the y label. House colours | What each past outcome adds to the pre-cue level, by time since it: a reward tail in DA (τ ≈ 6.6 s) and movement, little in NE |
| 31 | `slide31_tail_removed_rpe_slopes` | `s31` → `precue_state.PLOTS["fig5b_tail_removed"]` | Title removed. Region codes removed. "rows" → "trials". Tick labels in words, rotated. Taller | RPE slope on unrewarded trials before and after removing the reward tail |
| 32 | `slide32_precue_da_and_rt` | `s32` → `precue_state.PLOTS["fig4_rt"]` (left panel) | Deck crop redrawn as its own figure. Title and tick labels in words ("resp", "2-back") | Pre-cue DA predicts a faster next response, and that goes once the reward tail and recent history are removed |

## Notes

- "Kept trials", the trial rule behind every per-trial figure (`shared/trial_table.trial_flags`), in one sentence:
  trials with no response, trials with automatic (free) water, and the trial right after an automatic-water trial are
  left out.
- Slide 12: the empty lick-rate columns outside lick bouts are in the module figure too; lick rate is zero there, so
  no correlation is defined.
- Aspect ratios follow the deck crops. Slides 9, 12, 15, 16 and 31 are slightly taller, so their rotated labels fit.
