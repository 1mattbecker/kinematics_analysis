# Does LC spiking encode reaction time? Results

_2026-12-01. Plan: `docs/lc_rt_encoding_plan.md`. Notebook: `code/eph_12_lc_rt_encoding.ipynb`, run locally on
the spike trains exported from Code Ocean (`export_spikes_for_local.py`) and `kin_09`'s trial table._

**Data.** 92 LC units, 29 sessions, 15 mice, 10,281 included trials (123–541 per unit). The median RT is 116 ms.
The cue burst peaks at 10–20 ms (50 Hz against 4 Hz before the cue).

**Method.** A count window is used only on trials whose movement starts at least 25 ms after the window ends.
The statistic is the Spearman r between the spike measure and RT per unit, with each series' 50-trial running
median removed and a p from shifted trial order. r > 0 means more spikes (or a later first spike) go with a
slower response. Units at p < 0.05 are counted against the 5% expected by chance.

## Answers

| Question | Result |
|---|---|
| Baseline firing (−1 to 0 s) | 26/92 units (18 more spikes → slower, 8 → faster; 20 after FDR). 20–32% of units with any one mouse left out. Unchanged without pre-cue tongue movement (28/87), with reward history and previous RT removed (25/92), and without detrending (28/92). |
| Burst size (count in 0–40 ms; none on 30% of trials, one on 55%, two or more on 15%) | 21/90 units, 17 with a larger burst before faster responses; 16–28% with any one mouse left out. Spike or no spike in the window gives the same (20/90, 19 faster; 20/75 with a 50 ms guard). Given the baseline count 13/90, and 7% (chance) without mouse 751004. The effect is in three mice: median RT on trials with no spike against trials with a spike is +19% in 751004, +15% in 784806 and +12% in 751181, and between −12% and +7% in the other twelve (all units, none selected). |
| Burst timing (first spike in 0–40 ms) | 23/87 units, 17 with a later first spike before slower responses. On trials with exactly one spike, where the count is fixed, 20/85 (17 later → slower), 17–28% with any one mouse left out, 23/85 with reward history and previous RT removed, 13/56 with a 50 ms guard. |
| Baseline and burst in the same units | Of the 17 units with a larger burst before faster responses, 13 also fire more at baseline before slower responses (4 mice). Across trials a higher baseline count goes with a smaller burst (median r −0.27 in these units, −0.16 in all 90, below 0 in 78). With each count tested given the other, 10 of the 17 keep the burst relation, 11 a baseline relation and 8 both (7 of 751004's units and 1 of 784806's). Over all units, baseline given the burst count is unchanged (26/90, 22–32% with a mouse left out). |
| Time course (50 ms windows) | About 10% of units per window through the whole second before the cue, mostly more spikes → slower, with no particular time. Windows on the burst are mostly more spikes → faster. After 100 ms the share is 30%, and 6% without mouse 782394. The 40–100 ms epoch: 18/62 units, 11 of them 782394's. |
| Direction | A unit's baseline r repeats between odd and even trials (Spearman +0.65 across units). Across units, baseline r and burst r are anticorrelated (−0.47). Two sets of units do not overlap: the 17 with a larger burst before faster responses (6 mice; 14 of them in 751004, 784806 and 751181) and the 13 with more firing after the burst before slower responses (3 mice; 11 in 782394, from both of its sessions). None of the 15 burst units tested after the burst is in the second set, none of the 13 is at p < 0.05 in the burst test, and no mouse has units of both kinds. Firing rate, opto-tag and CCF position do not separate the signs. |
| Size of the effect | Held-out R² of detrended log RT from a unit's baseline and burst counts has a median below 0 (above 0 in 21/92 units). Reward history and previous RT give 0.17; adding the LC counts changes it by −0.003 per unit and −0.006 per session with all units. In the units at p < 0.05, r² is 3–4%. |

| RT to the first lick (§8) | The first lick (lickometer contact; the task's choice time) comes a median 101 ms after the first movement on video, bimodally: within 30 ms on 31% of trials (the first movement is the lick) and about 150–250 ms later on most others (a movement before the lick). The two RTs correlate +0.47 per session after detrending. On the same trials and windows, with log first-lick RT: baseline 20/92 (first movement 25/92), burst count 11/90 (21/90), spike or no spike 12/90 (20/90), first-spike time on one-spike trials 11/84 (19/84), after the burst 8/62 (17/62). Of the units at p < 0.05 with first-movement RT, 5–8 per test stay at p < 0.05 with the same sign. Per unit, r with lick RT is mostly the same sign and smaller; the first-spike-time relation loses its sign (16 slower → 5 slower, 6 faster). Choosing trials by the lick instead (lickometer only) gives similar counts. |

## What this supports

1. **Pre-cue firing rate carries the most robust relation to RT.** It is present in about a quarter of units, is
   stable within a unit, survives every control in the notebook and does not depend on any one mouse. It is
   small, and its sign differs between units (more firing before slower responses in two thirds of them), so
   the firing rate averaged over units does not differ between fast and slow trials.
2. **A weaker or later response to the cue goes with a slower RT, in a minority of units concentrated in three
   mice.** With about one spike in the window, the count, whether there is a spike at all and the time of the
   first spike are three readings of one response, and the notebook does not rank them against each other. The
   count relates to RT on all trials (trials with no spike are the slow ones), and the first-spike time relates
   to RT with the count fixed at one spike, so timing carries something the count does not. In the units that
   show it, RT is about 1% longer per ms of first-spike delay, close to 1 ms per ms at the median RT (outside
   the notebook; these units were selected for the relation, so the size is biased upward). A delay shared by
   LC and the motor response, such as when the cue is registered, would give this pattern; so would firing tied
   to the start of very fast movements. The data do not separate the two.
3. **In the units with the burst relation, baseline and burst are partly one axis.** They fire more before the
   cue and less to the cue on slow trials, the pattern of high tonic and small phasic firing. In 751004 most
   units keep both relations when each is tested given the other; in the other mice the burst relation is not
   separable from the baseline one.
4. **Firing between the burst and the movement relates to RT mainly in one mouse.** 782394's slow trials have a
   second, cue-locked wave of firing at about 80–250 ms, followed by firing below the pre-cue rate until the
   movement. It is in both of its sessions (consecutive days; 5 of 9 and 6 of 7 units at p < 0.05) and visible in
   most single units of the second. What that wave is has not been checked. 751769, the next slowest mouse (9
   units tested), has no unit with this relation. The same plot for every mouse and session is in
   `data/figures/eph_12_lc_rt_encoding/rt_sorted/` (`SAVE_RT_SORTED = True` in the notebook).
5. **LC firing is not only following the movement.** All three epochs before onset relate to RT in more units
   than chance, and the RT-sorted firing shows no band following movement onset on slow trials.
6. **Reward history does not explain the unit counts, and LC adds no prediction beyond it.** The units stay
   with reward history and previous RT removed, but those two covariates predict RT far better than any unit,
   and adding LC counts does not improve the prediction.

## Against the earlier notebooks

- `eph_10` (pre-cue coupling in 26/90 units on trials without movement, 22 slower) is reproduced.
- `eph_11` (count before onset in 27/92 units; the slower-signed ones mostly in 782394) agrees with the
  after-burst result here.
- `eph_11` concluded that the time of the first spike adds nothing beyond the count. Here the first-spike time
  relates to RT with the count fixed at one spike. `eph_11`'s timing terms were 25 ms and wider bins inside the hazard
  model; the first-spike time varies by about 7 ms across trials. `eph_01` §14's latency result (15 units,
  later first spike → slower) agrees with the result here.
- `eph_01`'s 0–0.2 s count mixes the burst, the firing after it and the movement, which is why its signs split
  by RT range.

## Limits

- Measured to the first lick, every relation is weaker; the burst relations and the after-burst relation about
  halve, the baseline relation least. RT measured from video is needed to see them at the strength reported
  here.

- Signs cluster by mouse, so a unit type and a mouse cannot be told apart with these recordings.
- The held-out R² uses counts only; the first-spike time is not in it.
- The count is not tested given the first-spike time: that test leaves out the trials with no spike, and among
  the rest a late first spike leaves less of the window for a second. An earlier version of this document
  concluded from it that burst size adds nothing (3/87); that conclusion is withdrawn.
- The burst relation and the after-burst relation sit in different mice with different RT ranges (medians
  97–172 ms against 313 ms), so unit type, mouse and RT range cannot be told apart.
- The first-spike check restricted to 5–25 ms (15/82 units) is outside the notebook.
- These are correlations in time order. Whether LC firing changes RT needs stimulation.

## Open

1. What 782394's second wave of firing on slow trials is (an untracked movement is one possibility).
2. Whether the burst-timing relation survives a motor onset earlier than the video onset (jaw keypoint), since
   it rests on RTs of 65–90 ms.
3. Whether the sign of the baseline relation follows the `eph_09` axes (waveform, MERFISH, projection target).
