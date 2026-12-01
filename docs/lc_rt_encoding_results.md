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
| Burst size (count in 0–40 ms) | 21/90 units, 17 with a larger burst before faster responses. Given the baseline count 13/90, and 7% (chance) without mouse 751004. Given the time of the first spike 3/87 (chance). |
| Burst timing (first spike in 0–40 ms) | 23/87 units, 17 with a later first spike before slower responses. Given the burst and baseline counts 20/87 (18 later → slower), 16–27% with any one mouse left out, in 11 mice. With a 50 ms guard (RT ≥ 90 ms) 9/71, and 5–16% with one mouse left out. |
| Time course (50 ms windows) | About 10% of units per window through the whole second before the cue, mostly more spikes → slower, with no particular time. Windows on the burst are mostly more spikes → faster. After 100 ms the share is 30%, and 6% without mouse 782394. The 40–100 ms epoch: 18/62 units, 11 of them 782394's. |
| Direction | A unit's baseline r repeats between odd and even trials (Spearman +0.65 across units). Across units, baseline r and burst r are anticorrelated (−0.47). Signs cluster by mouse: 751004 has 9 of the 18 baseline-slower units (all its units), 782394 has 4 of the 8 baseline-faster and 11 of the 13 after-burst-slower units. Firing rate, opto-tag and CCF position do not separate the signs. |
| Size of the effect | Held-out R² of detrended log RT from a unit's baseline and burst counts has a median below 0 (above 0 in 21/92 units). Reward history and previous RT give 0.17; adding the LC counts changes it by −0.003 per unit and −0.006 per session with all units. In the units at p < 0.05, r² is 3–4%. |

## What this supports

1. **Pre-cue firing rate carries the most robust relation to RT.** It is present in about a quarter of units, is
   stable within a unit, survives every control in the notebook and does not depend on any one mouse. It is
   small, and its sign differs between units (more firing before slower responses in two thirds of them), so
   the firing rate averaged over units does not differ between fast and slow trials.
2. **The burst relates to RT through its timing.** The spike count adds nothing once the time of the first spike
   is known, and the timing relation holds on trials with exactly one spike in the window (20/85, a check outside
   the notebook). It weakens by half when responses faster than 90 ms are left out, so it rests on the fastest
   responses. In the units that show it, RT is about 1% longer per ms of first-spike delay, close to 1 ms per ms
   at the median RT (outside the notebook; these units were selected for the relation, so the size is biased
   upward). A delay shared by LC and the motor response, such as when the cue is registered, would give this
   pattern; so would firing tied to the start of very fast movements. The data do not separate the two.
3. **Firing between the burst and the movement relates to RT mainly in one mouse.** 782394's slow trials have a
   second, cue-locked wave of firing at about 80–250 ms, followed by firing below the pre-cue rate until the
   movement. What that wave is has not been checked.
4. **LC firing is not only following the movement.** All three epochs before onset relate to RT in more units
   than chance, and the RT-sorted firing shows no band following movement onset on slow trials.
5. **Reward history does not explain the unit counts, and LC adds no prediction beyond it.** The units stay
   with reward history and previous RT removed, but those two covariates predict RT far better than any unit,
   and adding LC counts does not improve the prediction.

## Against the earlier notebooks

- `eph_10` (pre-cue coupling in 26/90 units on trials without movement, 22 slower) is reproduced.
- `eph_11` (count before onset in 27/92 units; the slower-signed ones mostly in 782394) agrees with the
  after-burst result here.
- `eph_11` concluded that the time of the first spike adds nothing beyond the count. Here the direct test gives
  the opposite within the burst window. `eph_11`'s timing terms were 25 ms and wider bins inside the hazard
  model; the first-spike time varies by about 7 ms across trials. `eph_01` §14's latency result (15 units,
  later first spike → slower) agrees with the result here.
- `eph_01`'s 0–0.2 s count mixes the burst, the firing after it and the movement, which is why its signs split
  by RT range.

## Limits

- Signs cluster by mouse, so a unit type and a mouse cannot be told apart with these recordings.
- The held-out R² uses counts only; the first-spike time is not in it.
- Burst timing given the counts uses rank residuals; the exactly-one-spike check and the 5–25 ms check
  (15/82 units) are outside the notebook.
- These are correlations in time order. Whether LC firing changes RT needs stimulation.

## Open

1. What 782394's second wave of firing on slow trials is (an untracked movement is one possibility).
2. Whether the burst-timing relation survives a motor onset earlier than the video onset (jaw keypoint), since
   it rests on RTs of 65–90 ms.
3. Whether the sign of the baseline relation follows the `eph_09` axes (waveform, MERFISH, projection target).
