# Does LC spiking encode reaction time? Plan for `eph_12_lc_rt_encoding`

_2026-12-01. One notebook that answers the question with one statistic and one rule, in the order of the five
sub-questions. It replaces nothing; `eph_01`, `eph_05`, `eph_10` and `eph_11` stay as the longer workups._

## Why a new notebook

The earlier notebooks each used a different method (OLS on a 0–0.2 s count, ridge over time bins, detrended
rank correlation, a discrete-time hazard model with likelihood ratios), different windows and different trial
sets, so their results cannot be read side by side. Three facts from that work shape this design:

- The median RT is about 110 ms and the cue-evoked burst peaks 10–20 ms after the cue. A fixed 0–0.2 s window
  holds the movement on most trials, so its count mixes firing before and after movement onset.
- Firing rate and RT both drift over a session, so a plain correlation across trials counts shared drift.
- Units differ in sign, and the units of one sign are concentrated in one or two mice (782394, 751004).

## Design

**One rule.** A spike can only be evidence about RT if it comes before the movement. A count window `[a, b]`
is used only on trials whose movement starts after `b + GUARD` (`GUARD` = 25 ms, because the tongue appears
on video slightly after the movement starts). No window ever contains the movement.

**One statistic.** For a unit and a window: Spearman r between the spike count and RT across trials, after
removing each series' 50-trial running median. r > 0 means more spikes go with a slower response. The p-value
comes from circular shifts of the trial order (`su.rank_corr_shift_null`), which keeps each series'
autocorrelation. Every section uses this statistic; only the window changes.

**One level of inference.** Units. Each section reports the number of units at p < 0.05 against the 5%
expected by chance (binomial), how many are positive and negative, the median r with a signed-rank test
across units, and the same numbers with each mouse left out (range).

**One data table.** Spike times are on Code Ocean only. `export_spikes_for_local.py` writes the filtered
units' full spike trains, on the session clock, to `scratch/for_local/eph_spikes/` (copied to
`data/for_local/eph_spikes/`): `spikes.parquet` (`session`, `unit_id`, `t`), `sessions.parquet` and
`filtered_ephys.pkl` (opto-tag, firing rate, CCF position per unit). The notebook cuts them around each go
cue of `kin_09`'s trial table (RT, inclusion, reward history, previous RT, movement in the second before the
cue), which is built the same way locally and on Code Ocean, so the analysis code is the same in both.

**Epochs** (fixed before looking at RT):

| Epoch | Window | Trials used |
|---|---|---|
| Baseline | −1 to 0 s | all included |
| Burst | 0 to 40 ms | RT ≥ 65 ms (about 92%) |
| After the burst | 40 to 100 ms | RT ≥ 125 ms (about 44%) |

## Sections

Each section is one sub-question: a figure that shows firing against RT, the statistic, and one printed line.

1. **A trial, and where RT falls in it.** RT distribution (pooled and per mouse) with the burst marked;
   population firing rate around the cue; one example unit's raster sorted by RT with movement onset drawn.
   Defines the epochs.
2. **Does baseline firing predict RT?** Baseline count vs RT. Two example units (count by RT quintile), r
   across units with the shift-null distribution behind it, units per mouse.
3. **Does the size or timing of the go-cue burst predict RT?** Which units have a burst (rate in 0–40 ms
   above baseline). Size: burst count vs RT on all eligible trials (trials with no spike included), spike or
   no spike, and the count given the baseline count. Timing: latency of the first spike in 0–40 ms vs RT, and
   the same on trials with exactly one spike (count fixed). The count is not tested given the first-spike time:
   with about one spike per trial the count, the presence of a spike and its time are readings of one response
   (revised 2026-12-01).
   Firing rate by RT tercile aligned to the cue, each trial cut at its own onset − guard.
4. **When does firing relate to RT?** The same statistic in 50 ms windows stepped by 10 ms from −1 s to
   +250 ms, each window on the trials that have not yet moved. Units × time heat map of r, the share of units
   at p < 0.05 per window against 5%, and the number of trials and units left in each window. A second panel:
   all trials sorted by RT, firing aligned to the cue, onset drawn, which shows whether any firing follows the
   movement instead of the cue. No movement-aligned correlation: aligned to onset, the cue burst sits at −RT,
   which relates firing to RT by construction. The RT-sorted plot per mouse and per session is written to
   `FIG_DIR/rt_sorted/` with `SAVE_RT_SORTED = True`.
5. **Which units fire more before fast responses and which before slow ones?** Is the sign a property of the
   unit: r from odd vs even trials; r in one epoch vs another. Is it graded: count by RT decile for each sign,
   with the sign taken from the other half of the trials. Baseline and burst in the same units: each count
   alone and given the other (two 3 × 3 grids of units, a per-unit plot, the two counts across trials). Who the
   units are: per mouse, session median RT,
   baseline rate, burst size, opto-tag, CCF position by sign.
6. **How much of RT does LC firing predict, and what survives controls?** Held-out R² of log RT (5
   contiguous folds) from baseline count, burst count, both, behavioural covariates (reward history, previous
   RT, trial number), and covariates plus LC; per unit and per session with all simultaneously recorded
   units. One robustness table repeating the headline counts of sections 2–4: trials without tongue movement
   in the second before the cue, covariates removed, guard 0 and 50 ms, no detrending.
7. **Which model do the data support?** A table built from the numbers above, one row per model.

## Models and what each predicts here

| Model | Mechanism | Prediction |
|---|---|---|
| Tonic state | Pre-cue firing rate sets how ready the animal is | Baseline r differs from 0 in more units than chance, repeats across halves, survives controls |
| Burst | A larger or earlier cue burst speeds the response | Burst count or latency relates to RT given baseline |
| Sustained firing | Firing after the burst, before the movement, delays or advances it | Windows after 40 ms relate to RT on trials not yet moving |
| Movement-driven | LC fires because of the movement | Nothing before onset relates to RT; firing follows onset in the RT-sorted plot |
| Shared behavioural state | Reward history and engagement move both firing and RT | Effects disappear with covariates removed; LC adds no held-out R² beyond covariates |

The models are not exclusive. Section 7 reports, for each, the count of units, the sign split, the effect
size and whether it survives the controls.

A physiological prior, stated in the notebook as a prior: with RT near 110 ms and the burst at 10–40 ms, the
burst precedes a typical movement by 70–100 ms. LC axons conduct slowly and noradrenergic receptors act over
100 ms or more, so a burst-to-RT correlation on fast trials more likely reflects a shared input than the
burst causing the movement. Correlation in this notebook does not separate these; stimulation would.

## Out of scope

Vigor (`eph_10`), spike synchrony and the hazard model (`eph_11`), anatomy axes (`eph_09`), the 0–0.2 s and
0–0.5 s windows of `eph_01`–`eph_03` and `eph_08`.

## Files

- `code/eph_12_lc_rt_encoding.ipynb` (built 2026-12-01; results in `docs/lc_rt_encoding_results.md`)
- `code/export_spikes_for_local.py`
- `code/spike_rt.py`: new functions for windowed counts from the spike table and the per-unit statistic
  (existing functions unchanged)
