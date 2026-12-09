# M-14 `movement_effectors`, step 1: raw look (licks vs whisker pad vs whole frame)

Question (C.4): M-2, M-3, M-6 and M-7 use the bottom camera's whole-frame ME. Which effector carries the relation
with DA and NE: licking, whisking (side-camera whisker-pad ROI) or whole-face/body movement (bottom and side whole
frame)?

Script: `docs/dane_ports/m14_effectors_raw.py` (run from `code/dane`, 4 workers, ~10 min with the cache build).
Output: `/root/capsule/scratch/dane/m14/` (printed numbers `m14_effectors_raw_output.txt`; tables `counts.csv`,
`sessions.csv`, `movement_pairs.csv`, `movement_in_out.csv`, `signal_movement.csv`, `regression.csv`, `sites.csv`;
figures `fig0`-`fig3`). No shared or analysis code changed; `analysis.signal_correlation.xcorr_shift_null` is
imported by the script only.

## Inputs and n at every filter

Traces on the 20 Hz FIP grid of `DANE_bilateral` (`fsn.load_sessions`, stored window, z-scored dF/F):
lick rate (lickometer, both spouts, Gaussian σ 0.1 s, Hz); whisker pad (`SideCameraRight`, `roi="whiskerpad_box"`),
side whole frame, bottom whole frame (all `floor_sd`, binned onto the grid with `me_on_grid`'s binning).

| step | sessions | mice |
|---|---|---|
| DANE_bilateral session table | 296 | 15 |
| usable bottom camera | 258 | 15 |
| usable side camera | 231 | 14 |
| side whisker-pad ROI present (all usable side cameras) | 231 | 14 |
| bottom and side (and whisker pad) usable: these sessions count for the site rule | 224 | 14 |
| site rule (≥ 5 such sessions): 31 of 36 candidate sites kept (dropped 809491 latNAcc(L) 2, 815334 PL(L) 4, PL(R) 4, 818586 PL(L) 4, latNAcc(L) 4) | 220 | 13 |
| analysed (no extraction failures; no grid cropping needed, no empty ME bins) | 220 | 13 |

Sites: latNAcc 21 (13 mice, 340 session × site fits), medNAcc 2 (2 mice, 53), PL 8 (7 mice, 77). 818586 is lost
entirely (4 sessions with both cameras). Pooling: session → site → animal; mean ± SEM across animals, Wilcoxon
across animals. medNAcc (2 mice) is in the output but not discussed.

Lick bouts: licks split at gaps > 0.7 s. Inside = bout span ± 25 ms (a one-lick bout keeps its bin): median 12.9%
of the session (IQR 11.4-15.5%). Outside = more than 0.5 s from any bout: median 68.1%. The rest (~19%) is the
0.5 s guard around bouts and is in neither. Median 868 bouts and 4006 licks per session (many one-lick bouts).

## 1. Movement traces among themselves (13 mice)

| pair | r0 all | r0 inside bouts | r0 outside |
|---|---|---|---|
| lick × bottom | 0.55 ± 0.02 | 0.25 ± 0.02 | undefined (lick rate 0) |
| lick × side | 0.46 ± 0.02 | 0.15 ± 0.02 | undefined |
| lick × whisker pad | 0.46 ± 0.02 | 0.16 ± 0.02 | undefined |
| side × bottom | 0.93 ± 0.01 | 0.75 ± 0.02 | 0.95 ± 0.00 |
| whisker pad × bottom | 0.92 ± 0.01 | 0.68 ± 0.02 | 0.94 ± 0.00 |
| whisker pad × side | 0.90 ± 0.01 | 0.57 ± 0.03 | 0.93 ± 0.00 |

All 13/13 positive. Cross-correlation peaks are at 0 lag (lick × side: lick rate 34 ms later than side ME, 12/13).
Inside vs outside bouts (animal means): ME is ~3x higher in bouts (bottom 2.30 vs 0.74 SD above floor) but varies no
more there (SD in/out: bottom 0.71 vs 0.81, whisker pad 0.77 vs 0.87, side 0.83 vs 0.86). Share of session
variance: lick rate 78% inside bouts (13% of time); the ME traces 22-28% inside bouts and 51-55% outside (67% of
time). **At 20 Hz the three ME traces are nearly the same signal outside licking (r 0.93-0.95); they separate only
during licking (0.57-0.75), where the bottom camera sees the tongue/jaw and the whisker pad least.**
Figures: `fig0_example_traces.png`, `fig1_movement_pairs.png`, `fig1b_in_vs_out.png`.

*Else:* r 0.93 at 20 Hz says nothing about faster structure (the whisking band, 16-30 Hz in ME, is averaged away by
the 50 ms bins); the whisker-pad ROI also contains face edge, so it is not pure whisking.

## 2. DA and NE × each trace (zero-lag r; peak − shift-null; + lag = DA/NE later)

DA, lateral NAc (13 mice, 21 sites):

| trace | all time r0 | inside bouts r0 | outside bouts r0 | outside: peak − null |
|---|---|---|---|---|
| lick rate | **0.51 ± 0.02** | **0.32 ± 0.02** | — | — |
| whisker pad | 0.23 ± 0.02 | 0.03 ± 0.02 (7/13, p 0.31) | 0.01 ± 0.02 (p 0.45) | 0.11 ± 0.01 |
| side whole frame | 0.27 ± 0.02 | 0.15 ± 0.02 | 0.02 ± 0.02 (p 0.38) | 0.12 ± 0.01 |
| bottom whole frame | 0.30 ± 0.02 | 0.11 ± 0.02 | 0.03 ± 0.02 (p 0.19) | 0.13 ± 0.01 |

NE, PL (7 mice, 8 sites):

| trace | all time r0 | inside bouts r0 | outside bouts r0 |
|---|---|---|---|
| lick rate | 0.32 ± 0.02 | 0.07 ± 0.02 (6/7) | — |
| whisker pad | 0.49 ± 0.02 | 0.18 ± 0.03 | 0.44 ± 0.02 |
| side whole frame | **0.52 ± 0.02** | **0.32 ± 0.03** | 0.45 ± 0.02 |
| bottom whole frame | 0.51 ± 0.03 | 0.27 ± 0.03 | 0.45 ± 0.03 |

All-time peaks: DA × lick at −0.06 s (DA slightly before the lick-rate peak, i.e. the smoothed rate), DA × ME at
−0.03 to −0.07 s; NE × ME at +0.10 s (NE later), NE × lick +0.03 s. Every session beats its shift null for every
all-time pair (p_peak < 0.05 in 100%).

- **DA follows licking, NE follows face/body movement.** DA's all-time relation with ME (0.30) is about what licking
  passes on through ME (lick × bottom r 0.55); outside bouts DA and ME are uncorrelated at zero lag (0.01-0.03, n.s.).
  Outside bouts DA's cross-correlation with ME is small and biphasic (fig2b: dip at ~+0.2 s, peak ~0.09 at +0.6 s, 13/13
  above null, peak − null 0.11-0.13): DA rises ~0.6 s after a movement outside licking, which is likely the go cue
  (a cue-evoked movement step, `s4_rtme_why.md`, then the cue DA response) rather than movement itself.
- **NE's relation with ME survives outside licking almost intact** (0.51 → 0.45 for bottom), the same for all three ME
  traces, and is weak with lick rate inside bouts (0.07). Inside bouts NE goes with the side whole frame (0.32) more than
  the whisker pad (0.18).
- Figures: `fig2_signal_r0.png` (r0 strips), `fig2b_signal_xcorr.png` (cross-correlations, animal mean ± SEM).

*Else:* DA × lick rate also carries reward: rewarded trials have long consummatory bouts and a large DA response, so
"licking" here includes outcome (M-7/M-10 separate these). NE × ME outside bouts includes cue- and arousal-linked
movement (the cue startle); this step does not separate task events from movement.

## 3. Unique contributions (lagged −1…2 s, 61 lags per trace, 5-fold contiguous-block CV R²)

| | lick | whisker pad | side | bottom | 3 ME | all four |
|---|---|---|---|---|---|---|
| DA latNAcc, R² alone | **0.334** | 0.095 | 0.109 | 0.135 | 0.209 | 0.373 |
| DA latNAcc, unique | **0.164** (13/13) | 0.011 | 0.010 | 0.006 | | |
| NE PL, R² alone | 0.124 | 0.353 | **0.376** | 0.366 | 0.386 | 0.394 |
| NE PL, unique | 0.008 (7/7) | 0.001 (4/7, p 0.3) | 0.012 (7/7) | 0.006 (7/7) | | |

DA: lick rate alone explains 90% of the four-trace R²; the three ME traces add 0.039 together beyond licks
(0.373 − 0.334), and none is preferred. Unique R² sums to 51% of the total. NE: any one ME trace gives 90-95% of the
total; licks add 0.008. The three ME traces are interchangeable (unique R² sums to 6% of the total: shared variance).
Figure: `fig3_regression.png`.

*Else:* the lick-rate trace is a smoothed event train and the ME traces are continuous, so lagged-kernel fits favour
neither in principle, but lick rate is an event code for reward consumption too (see 2). The ME traces' near-identity
at 20 Hz caps how much this step can say about whiskers vs whole face.

## What the module would contain

`analysis/movement_effectors.py`, selection: site rule on sessions with both cameras usable (as here).
1. Movement traces among themselves: r0 all / in / out of bouts, cross-correlation, in-vs-out level and variance.
2. Signal × trace correlations with shift nulls, all / in / out of bouts (the masked FFT r is new; it would go into
   `shared/signal.py` if a second module needs it).
3. Lagged regression: R² alone, together, unique, with a shifted-trace null per trace.
Likely additions after Matt's direction: the same regression with the task model (M-3's `events` design) in, so
"movement" is movement beyond the go cue and outcome; a whisking-band (16-30 Hz) power trace from 500 Hz ME as a
fifth trace, since the 20 Hz whisker-pad trace is not whisking-specific; lick-rate vs bottom ME in M-2's movement
types.

## Choices I made

- **Selection:** sessions with bottom, side and whisker-pad usable count for the site rule (224 → 220 sessions, 13
  mice). Alternative: site rule per trace on its own camera (258 sessions for bottom); matters for n, not likely for
  the pattern.
- **Lick rate:** counts per 50 ms bin × 20, Gaussian σ 0.1 s. Alternatives: no smoothing, or a bout indicator;
  changes r magnitudes (smoothing raises r with slow DA), not the DA-vs-NE contrast.
- **Bouts:** gap > 0.7 s; inside = span ± 25 ms; outside = > 0.5 s from any bout, the 0.5 s guard excluded from
  both. Alternative: outside = complement of inside; would put pre-lick movement into "outside" and likely raise DA × ME
  there.
- **Masked correlation:** Pearson over samples whose movement time is in the mask, DA/NE at t + lag (may fall
  outside the mask); null = circular shifts of DA/NE ≥ 60 s, 200 per session, same shifts for every mask and trace.
  For all time `xcorr_shift_null` (non-circular observed curve); inside/outside use the circular curve (edge wrap
  of 3 s in ~75 min: negligible).
- **Peak r** = largest |r| within ±3 s; inside bouts this often picks a negative trough at −0.5 s, so r0 is the more
  readable number there.
- **Regression:** traces z-scored per session, lags −1…2 s, ridge 1e-3 × mean diagonal (intercept unpenalised),
  5 contiguous folds, R² against the training-fold mean. No task regressors and no shifted-trace null yet.
  Alternative with the task model in would likely shrink lick rate's DA share most (outcome and licks overlap).
- **ME scale:** `floor_sd`; irrelevant for r and R² (each trace standardised).
- **Not used:** the S-4 trial table (this step is continuous-time only).

## Open questions for Matt

1. Is DA × licking here reward (consumption) or licking? Next step could be the regression within the M-3 task model,
   or DA × lick rate inside unrewarded vs rewarded bouts.
2. The ME traces are ~the same signal at 20 Hz outside licking. Should "whisking" be a 16-30 Hz band-power trace from
   the 500 Hz whisker-pad ME (as `men_06` §8) rather than the ROI's 20 Hz mean?
3. The DA × ME peak at +0.6 s outside bouts: check whether it is the go cue (drop ±1 s around cues) before reading it
   as movement.

## Check 2026-12-09: the DA × ME peak at +0.6 s is not the go cue (open item 3)

Script `docs/dane_ports/m14_gocue_check.py` (reads step 1's cache; outputs `scratch/dane/m14/gocue_check/`,
figure `xcorr_masks.png`). Same 220 sessions, 13 mice; same masked cross-correlation and shift null. The "outside
lick bouts" mask is narrowed by removing every cue period (go cue −0.5 to +3 s). Time kept, session medians: outside
bouts 68%, outside bouts and cue periods 51%, outside cue periods only 60%.

| DA lateral NAc (13 mice) | outside bouts | outside bouts and cue periods |
|---|---|---|
| × bottom ME, zero-lag r | +0.030 (10/13, p 0.19) | +0.021 (9/13, p 0.38) |
| × bottom ME, peak − null | +0.125 (13/13) | +0.136 (13/13) |
| × side ME, peak − null | +0.120 (13/13) | +0.132 (13/13) |
| × whisker pad, peak − null | +0.113 (13/13) | +0.125 (13/13) |

- **Not the go cue.** With the cue periods removed, the biphasic curve stays: a dip at about +0.15 s and a peak
  of about 0.10 at +0.6 s. It is slightly larger, not smaller. Outside licking and outside the task's cue periods, DA
  is lower ~0.15 s after movement and higher ~0.6 s after it.
- **NE PL (7 mice) is unchanged.** Peak r 0.47–0.50 at +0.10 s in every mask.
- **Alternatives:**
  - the 3 Hz zero-phase filter on `df_fip` rings around a sharp change, which could produce part of a dip–peak pair;
  - movement outside licking and cues still includes outcome-related movement (bouts end, but the mouse keeps
    moving after drinking) and grooming;
  - DA could lead a movement that the ME cross-correlation smears over ±0.5 s.
- **Choices:**
  - The cue period is −0.5 to +3 s, which covers the response and most outcomes. Alternative: ±1 s as first
    proposed. A wider window is stricter.
  - Shifts and masks as in step 1.
