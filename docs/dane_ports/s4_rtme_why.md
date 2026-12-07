# S-4: why `rt_me` exists on only 7% of trials

Question (Matt, 2026-12-07): the S-4 table's `rt_me` (go cue to the first bottom-camera ME onset in [go cue,
choice]) is found on few trials. "The mouse is already moving at the cue" should not hold, since go cues come on a
flat hazard. What is the real reason?

Scripts (run from the repo root, after `cd code/dane` for the first):
`s4_rtme_why_extract.py` (per-session cache, reproduces the table's onsets exactly; 1 min on 6 workers),
`s4_rtme_why.py` (numbers + figures 1-5; 1 min), `s4_rtme_why_video.py` (frame-exact clips from S3 + figure 6;
~1.5 min). Output and figures: `/root/capsule/scratch/dane/s4/rtme_why/` (printed numbers in
`s4_rtme_why_output.txt`, rules in `rules_summary.csv`, clip alignment in `video_alignment_check.csv`, the 20 clips in
`clips/`). No shared code changed.

## Answer

1. **Matt is right: ME is not up before the cue.** Median session z of the onset trace is -0.6 from -2 s to the cue,
   z > 2.5 at the cue on 0.6% of kept trials, an onset in -0.5..0 s on 1.2%. The cue-aligned average is flat to the cue.
2. **The movement starts at the cue, as a step.** 500 Hz ME jumps 10-14 ms after the cue (floor_sd 0.87 -> 1.86 at
   14 ms, 2.45 at 50 ms) and stays on a plateau until after the lick. Per trial, ME 10-40 ms after the cue is > 1.5x the
   pre-cue level on 70% of trials (median ratio 2.4). It is the same on trials without a response (1.70 at 14 ms), so
   its start is cue-evoked, not lick preparation; kept trials then rise ~0.5 more by 50 ms and stay up longer.
   The step's timing does not depend on lick RT (figure 1, RT bins; figure 3, heat maps sorted by RT).
3. **The onset rule misses that step because the plateau sits below 2.5 session SDs.** Median z on the plateau
   (50-200 ms) is 1.4; 2.5 SD is about the 98.6th percentile of the session's ME (1.4% of task samples are above it).
   Kept trials without `rt_me` (n = 106,541 of 115,123):

   | reason (first that applies) | trials | share of kept |
   |---|---|---|
   | `rt_me` found | 8,582 | 7.5% |
   | z never reaches 2.5 between cue and choice | 60,498 | 52.6% |
   | z crosses 2.5 but stays above < 30 ms (`min_run_s`) | 45,424 | 39.5% |
   | suppressed by the 0.5 s refractory | 303 | 0.3% |
   | z already > 2.5 at the cue | 150 | 0.1% |
   | other | 166 | 0.1% |

   Max z between cue and choice: quartiles 2.08 / 2.46 / 2.88. Where z touches 2.5 it is a 10-20 ms flicker on the
   plateau (1 sample: 37,523 trials; 2: 11,508; >= 3: ~5,400), so the 30 ms run removes it. The refractory, the
   cue twitch merging with the movement, and pre-cue movement explain < 1% each.
4. **Video** (figure 6; 20 trials in 4 sessions, 4 mice, half with and half without `rt_me`): on trials where the
   mouse is still before the cue, the whole face moves 10-40 ms after it: whiskers (largest), snout edge, forepaw,
   body edge; jaw and tongue join before the lick. Trials without an onset look the same, only the step is smaller
   relative to the session SD (e.g. 809491 t206), or the mouse was already whisking before the cue (809491 t247, t526;
   800886 t176, t260), so there is no step. No second, lick-locked rise is visible in whole-frame ME. Alignment:
   the clip's own mean |frame difference| matches the table's `me_clean` at shift 0 frames on all 20 clips
   (r 0.72-0.99; lowest in 800886, the darkest image).
5. **No ME onset rule tried tracks lick RT beyond what its search window builds in.** Any rule searching
   [cue, choice] correlates with RT by construction; the null ends each trial's window at another trial's RT
   (same session). Within-session Spearman with lick RT, median over sessions (kept trials):

   | rule | coverage | onset median (IQR), s | rho | rho, null |
   |---|---|---|---|---|
   | current `rt_me` | 7.5% | 0.12 (0.05-0.20) | 0.48 | 0.40 |
   | R0 local baseline + 5 SD, from the cue, 10 ms run | 79% | 0.020 (0.012-0.048) | 0.16 | 0.04 |
   | R1 local baseline + 5 SD, from cue + 30 ms, 20 ms run | 72% | 0.030 (0.030-0.050) | 0.19 | 0.06 |
   | R1, + 10 SD | 44% | 0.046 (0.030-0.084) | 0.28 | 0.11 |
   | R2 steepest rise in [cue + 30 ms, choice] | 99.6% | 0.080 (0.048-0.134) | 0.49 | 0.40 |
   | R2 steepest rise in [cue + 30 ms, cue + 0.5 s] (window not from RT) | 99.6% | 0.23 (0.11-0.36) | 0.03 | -0.01 |
   | R3 session z > 2.5, no 30 ms run, from cue + 30 ms | 45% | 0.080 (0.05-0.14) | 0.34 | 0.26 |

   Local baseline: per trial median of -0.5..0 s; SD = session median of the per-trial pre-cue robust SD (MAD x 1.4826);
   10 ms boxcar on the 500 Hz floor_sd trace. R1 piles up at its search start (30 ms) because the plateau is already
   above baseline there.

## Recommendation

- Whole-frame bottom ME measures a **cue-evoked movement at 10-20 ms**, on most trials, not the movement that leads to
  the lick. As a readiness/RT measure `rt_me` should not be used, and no threshold change rescues it.
- If an ME latency is wanted, **R0** (local pre-cue baseline, searched from the cue) gives one on 79% of kept trials; it
  is the latency of the cue response (median 20 ms) and carries a little RT information (rho 0.16 vs 0.04 null).
- For a movement onset that precedes the lick, use the tongue/jaw keypoints (kinematics batch, first movement) or an ME
  ROI over mouth and jaw (excluding whiskers and paw); the whole frame is dominated by whiskers.
- Side note: `counts.csv` row "kept with an ME onset before the choice (rt_me)" = 8,758 counts all trials; kept trials
  with `rt_me` are 8,582, out of 115,123 kept trials with bottom-camera ME (the 132,257 includes 17,134 kept trials in
  sessions without usable bottom ME).

## n at every filter

| step | sessions | mice | trials |
|---|---|---|---|
| S-4 table | 296 | 15 | 143,839 |
| with usable bottom-camera ME | 258 | 15 | 125,439 |
| kept (responded, no auto water, not after auto water) | 258 | 15 | 115,123 |
| no response (used only as the cue-only comparison) | | | 8,328 |
| rule correlations: sessions with >= 20 trials with an onset | 130-258 by rule (table above) | | |
| video | 4 (809491, 815334, 818586, 800886) | 4 | 20 (lick RT 0.12-0.3 s; 3 with + 3 without `rt_me` where available; 815334 and 800886 had 1 with) |

## Alternative explanations

- The step could include a non-movement image change at the cue (e.g. a light or reflection change). Against: the
  |frame difference| maps show moving whiskers, snout, paw edges rather than a uniform brightness change, and the
  size of the step differs with the animal's state; not tested directly (no blank-region check).
- 2.5 SD might be fine for whole-session movement bouts; the miss is specific to the cue-to-lick window, where
  movement is moderate. A different scale (e.g. ME per session above the plateau) changes coverage, not the fact that
  the onset is cue-locked.
- Inter-cue intervals have a 5.03 s minimum (quartiles 6.35 / 7.8 / 10.3 s), so after 5 s the cue is unpredictable;
  pre-cue anticipation within a trial is unlikely and the data show none on average, but a mouse could still time the
  5 s floor; not tested by ITI bin.

## Choices I made

- **Kept trials of sessions whose bottom camera passes the ME screen** (as the table); no-response trials only as a
  comparison. Alternative: all responded trials; would not matter (1,988 more).
- **Classification order** for the funnel (found > refractory > short run > above at cue > never reaches): a trial is
  counted under the first reason. Another order moves at most a few hundred trials.
- **Local-baseline rules**: baseline -0.5..0 s, noise = session median of per-trial MAD-SD, k = 5 and 10, runs of
  10-20 ms, 10 ms smoothing, 30 ms twitch exclusion for R1-R3. Untuned; other values shift coverage (k = 10: 44%)
  but all piled at the search start, so the conclusion likely holds.
- **Null for the rule correlations**: within-session permutation of RT used only to end the search window, one
  permutation (seed 0). A few permutations would tighten the null medians; the gaps are large relative to that.
- **Video**: 4 sessions picked by hand (two with high and two with low `rt_me` coverage), random trials with
  lick RT 0.12-0.3 s, clips -0.2..+0.4 s; maps use one colour scale per session. Small sample: describes, does not count.
- Correlations are Spearman within session (>= 20 trials), median over sessions; no animal-level test.
