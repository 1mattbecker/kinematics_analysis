# Stage 2. How do DA, NE and movement relate, and through which movement?

> **Rerun 2026-12-17 (I-5, branch `remote/dane-r-rerun`)** from the integrated `remote/dane-movement`, default settings: main 832 s + supporting 481 s. All 53 stored tables identical (`docs/dane_reorg/compare_rerun_2026_12_17.csv`). Figures unchanged (byte-identical). The numbers below stand.

_2026-12-11. Entry points `code/dane/analysis/signal_relations.py` (primary and sensitivity) and
`code/dane/analysis/signal_relations_supp.py` (supporting), run with their default settings. Tables and
figures: `/root/capsule/scratch/dane/reorg/signal_relations/` (supporting: `.../supp/`). Figures copied to
`docs/dane_results/figures/stage2/`. Branch `remote/dane-c-signal-relations`._

## What this stage asks, in plain words

Three continuous signals are recorded together at 20 Hz in head-fixed mice doing a foraging task:

- **DA**: dopamine in the nucleus accumbens (lateral NAc unless stated);
- **NE**: noradrenaline (LC axons) in prelimbic cortex (PL);
- **movement**: motion energy (ME) of the face and body from the bottom camera, plus lick rate from the
  lickometer (licks per second, smoothed with a 0.1 s Gaussian).

**Licks here are every lickometer event.** Unlike stages 1 and 3 to 6, this stage does not apply the 40 ms
refractory filter: `lick_rate` and `bout_masks` (`shared/coupling.py`, called from `analysis/signal_relations.py`
and `shared/movement_traces.py`) read the raw events. In the 258 sessions the filter removes 18,309 of 1,054,541
licks (1.7 %; S-4 trial table, `licks.csv`), so lick rate differs by about 2 % and the bout masks by at most 40 ms
at a bout's edge. Not rerun with the filter; reported as a difference between stages.

The question: when one signal goes up, do the others go up at the same moment, and which movement carries this?
"Inside lick bouts" means while the mouse is licking (licks less than 0.7 s apart, ± 25 ms). "Outside lick bouts"
means more than 0.5 s from any lick. The 0.5 s guard around bouts belongs to neither.

## Answer in brief

1. **NE goes with ME, DA goes with licking.** Zero-lag r over the session: NE–ME 0.53 (9/9 mice, 111 fits), DA–lick
   rate 0.50 (15/15, 392 fits), DA–ME 0.30 (15/15), DA–NE 0.21 (10/10, 127 sessions). NE–ME exceeds NE–lick rate by
   0.21 (9/9); DA–lick rate exceeds DA–ME by 0.21 (15/15) (section 2). The licking DA goes with is licking in the
   task, mostly after rewards: at lick bouts between trials DA does not change (stage 1 section 3: −0.02 z over 0–1 s,
   n.s.; net of matched controls without movement −0.075 or −0.055 z depending on the control window, section 3c), so
   the 0.50 is not a response to licking as such.
2. **Outside lick bouts DA is not correlated with NE (0.03, 7/10, p 0.28) or with ME (0.03, 12/15, p 0.11)**, while
   NE–ME stays at 0.46 (9/9). The DA–NE correlation is found in the 13 % of time the mouse licks (section 3).
3. **One ME trace is enough.** Outside licking the bottom, side and whisker-pad traces correlate at 0.93–0.95, and NE
   follows each about equally (0.49–0.52; effector set, 220 sessions, 13 mice) (section 4).
4. Supporting (section 6): no same-hemisphere advantage for DA–NE was detected (5 mice); most large DA transients have
   an NE partner (solo 0.15, chance 0.29), most NE transients do not (solo 0.59, chance 0.70; 127 sessions, 10 mice).

What else could explain it: DA varies less outside bouts, which would lower r even with the same coupling; inside
bouts DA and NE could both respond to reward rather than to each other.

The main number is the **zero-lag correlation r** between two traces over the session. Each session's r is compared
with 200 circular shifts of one trace (at least 60 s apart) as a null. Sessions are averaged into sites, sites into
mice. Means ± SEM are over mice, and the p values come from a Wilcoxon test over mice. **Coherence** (Welch, 51.2 s
segments) shows the same relation by frequency. It is reported minus the median of its shift null, for all time
only, because a 51 s segment cannot be restricted to licking.

## Inputs and n at every filter

Data: `DANE_bilateral` (fiber photometry, 296 sessions, 15 mice) and `fip_motion_energy_aligned` (ME).

**DA–NE (pair rule):** same-side lateral-NAc DA and PL NE in one session, one side per mouse, ≥ 3 sessions.

| step | sessions | mice |
|---|---|---|
| session table | 296 | 15 |
| same-side DA + NE pairs (session × side) | 134 | 10 |
| pair rule (one side per mouse, ≥ 3 sessions) | 127 | 10 |

**Signal × movement (site rule):** a site (mouse × fiber) is kept if it has ≥ 5 sessions with usable bottom-camera ME.

| step | sessions | sites | mice |
|---|---|---|---|
| session table | 296 | | 15 |
| with usable bottom-camera ME | 258 | 40 candidates | 15 |
| dropped (< 5 sessions): 809487 PL(R) 1, 809491 latNAcc(L) 2, 815334 PL(L) 4 and PL(R) 4 | | −4 | |
| kept | 258 | 36: latNAcc 24 (15 mice), medNAcc 2 (2), PL 10 (9) | 15 |
| fits: DA × ME / × lick rate (latNAcc + medNAcc) | 258 | 446 session × site fits (latNAcc 392) | 15 |
| fits: NE × ME / × lick rate (PL) | 106 | 111 | 9 |
| ME × lick rate (one per session) | 258 | | 15 |

**Effector set** (which movement): sessions where the bottom camera, side camera and side whisker-pad ROI are all
usable, then the site rule on those sessions.

| step | sessions | mice |
|---|---|---|
| usable bottom camera | 258 | 15 |
| usable side camera (whisker-pad ROI present in all) | 231 | 14 |
| all three usable | 224 | 14 |
| site rule: 31 of 36 sites kept (dropped 809491 latNAcc(L) 2; 815334 PL(L) 4, PL(R) 4; 818586 PL(L) 4, latNAcc(L) 4) | 220 | 13 |
| fits: latNAcc 21 sites (340 session × site fits, 13 mice); medNAcc 2 (53, 2); PL 8 (77, 7) | 220 | 13 |

medNAcc (2 mice) is in the tables but not discussed. Time per session (medians): 12.9% inside bouts, 68.1% outside,
about 19% in the guard. About 4000 licks and 870 bouts per session. No session was lost after selection.

**Empty ME bins.** No session has an empty ME bin between its first and last ME sample. In one session
(`818580_2025-11-17`) the ME trace starts 149.5 s after the photometry grid, so its first 2,990 bins at 20 Hz have no
ME. This stage crops each session to the span where ME is finite, so that session's signal × movement fits use
87,051 of 90,041 samples (`effector_sessions.csv`). Stage 3 keeps those bins and gives them the session's mean ME
(its "Missing samples").

## 1. Raw: one session

![correlation](figures/stage2/correlation.png)

`correlation.png`, top: 90 s of `800886_2025-09-03`. DA and lick rate rise together at every lick bout (green). ME
has many more peaks than lick rate, outside bouts as well. NE follows ME peaks, inside and outside bouts.

## 2. Description: all time

`correlation.png`, middle left (strip of mouse means) and bottom (coherence spectra; coherence by band).

| pair | zero-lag r (mean ± SEM) | mice > 0 | sessions above null | coherence − null, 0.02–2 Hz |
|---|---|---|---|---|
| DA–NE (127 sessions, 10 mice) | 0.21 ± 0.03 | 10/10 | 121/127 | 0.048 ± 0.008 |
| DA–ME (392 fits, 15 mice) | 0.30 ± 0.02 | 15/15 | 392/392 | 0.115 ± 0.008 |
| NE–ME (111 fits, 9 mice) | 0.53 ± 0.03 | 9/9 | 111/111 | 0.274 ± 0.023 |
| DA–lick rate (392, 15) | 0.50 ± 0.02 | 15/15 | 392/392 | 0.202 ± 0.015 |
| NE–lick rate (111, 9) | 0.32 ± 0.03 | 9/9 | 111/111 | 0.075 ± 0.006 |
| ME–lick rate (258 sessions, 15) | 0.55 ± 0.02 | 15/15 | 258/258 | 0.245 ± 0.021 |

All p ≤ 0.004 (Wilcoxon over mice; with 9–10 mice the smallest possible p is 0.002–0.004).

- **NE goes with ME, DA goes with licking.** NE–ME exceeds NE–lick rate by 0.21 (9/9 mice). DA–lick rate exceeds
  DA–ME by 0.21 (15/15). DA–ME is about as large as NE–lick rate (difference −0.02, p 0.43).
- **Coherence**: the top pairs keep their order in every band (NE–ME, then DA–lick rate and ME–lick rate); the two
  weak pairs do not (DA–ME minus NE–lick rate is +0.03 over all time and −0.04 at 0.1–0.5 Hz). All pairs fall off above 0.5 Hz. NE–ME is 0.63 (0.02–0.1 Hz) and
  0.56 (0.1–0.5 Hz) above null; DA–NE is 0.11 and 0.12.
- *Else:* lick rate is also a reward signal (rewarded trials have long consummatory bouts and a large DA response),
  so "DA goes with licking" includes outcome. The task model in stage 3 separates the two.

## 3. Conditional: inside vs outside lick bouts

`correlation.png`, middle (three strips: all time, inside, outside).

| pair | all time | inside bouts | outside bouts | outside − all (mice) |
|---|---|---|---|---|
| DA–NE (10 mice) | 0.21 ± 0.03 | 0.20 ± 0.03 | **0.03 ± 0.03 (7/10, p 0.28)** | −0.18 (0/10, p 0.002) |
| DA–ME (15 mice) | 0.30 ± 0.02 | 0.11 ± 0.02 | **0.03 ± 0.02 (12/15, p 0.11)** | −0.27 (0/15) |
| NE–ME (9 mice) | 0.53 ± 0.03 | 0.29 ± 0.02 | **0.46 ± 0.02 (9/9)** | −0.07 (0/9) |
| DA–lick rate | 0.50 | 0.31 ± 0.01 | undefined (rate 0) | |
| NE–lick rate | 0.32 | 0.08 ± 0.03 (7/9, p 0.04) | undefined | |
| ME–lick rate | 0.55 | 0.25 ± 0.03 | undefined | |

- **Outside licking, DA is not correlated at zero lag with NE or with ME.** The DA–NE correlation is the same inside
  bouts as over all time (0.20 vs 0.21) and near zero outside (0.03). So the whole-session DA–NE correlation is
  found only in the 13% of time the mouse licks.
- **NE–ME survives outside licking almost intact** (0.53 → 0.46). Inside bouts it is lower (0.29), and NE barely
  follows lick rate there (0.08).
- Stage 3 finds that ME, entered first, shares 0.183 of the 0.207 DA–NE covariance (section 3 there). Since DA is not
  correlated with ME or NE outside bouts here, that ME share must come from time inside lick bouts.
- *Else:* outside bouts each signal varies less and the time covers the inter-trial interval. A smaller variance of
  DA there would lower r even with the same coupling. Inside bouts DA and NE could both respond to reward rather
  than to each other. The 95/127 sessions "above null" for DA–NE outside bouts are two-sided: sessions with small
  r of either sign.

## 4. Which movement: lick rate, whisker pad, side or bottom whole frame (effector set)

![effectors](figures/stage2/effectors.png)

**The camera traces are one signal outside licking.** Mouse means over 13 mice:

| pair | all time | inside bouts | outside bouts |
|---|---|---|---|
| side × bottom | 0.93 | 0.75 | 0.95 |
| whisker pad × bottom | 0.92 | 0.68 | 0.94 |
| whisker pad × side | 0.90 | 0.57 | 0.93 |
| lick rate × bottom / side / whisker pad | 0.55 / 0.46 / 0.46 | 0.25 / 0.15 / 0.15 | undefined |

Inside bouts ME is about 3× higher (bottom 2.30 vs 0.74 SD above floor) but varies no more (SD 0.71 vs 0.81).
Lick rate puts 78% of its variance in bouts (13% of the time). The ME traces put 22–28% of theirs in bouts and
51–55% outside (67% of the time).

**DA and NE against each trace (zero-lag r, mouse means):**

| | lick rate | whisker pad | side frame | bottom frame |
|---|---|---|---|---|
| DA latNAcc (13 mice), all | **0.51** | 0.23 | 0.26 | 0.30 |
| DA, inside bouts | **0.32** | 0.03 (7/13, p 0.31) | 0.15 | 0.11 |
| DA, outside bouts | — | 0.01 (p 0.46) | 0.02 (p 0.38) | 0.03 (p 0.19) |
| NE PL (7 mice), all | 0.32 | 0.49 | **0.52** | 0.51 |
| NE, inside bouts | 0.07 (6/7) | 0.18 | **0.32** | 0.27 |
| NE, outside bouts | — | 0.44 | 0.45 | 0.45 |

- DA's relation with ME is consistent with what licking passes on through ME (no partial correlation here; stage 3
  separates them): lick × bottom is 0.55, DA × bottom 0.30, and
  outside licking it is gone.
- NE goes with face and body movement whichever camera trace is used. Inside bouts it goes with the side whole frame
  (0.32) more than with the whisker pad (0.18).
- So one ME trace (bottom whole frame, the default) is enough for stage 3 onward.
- *Else:* 20 Hz bins average away whisking (8–15 Hz), and the whisker-pad ROI also contains the face edge, so this
  does not test whisking itself. The lagged regression of these traces (unique variance, M-14 §3) is stage 3's: its
  code is in `docs/dane_ports/m14_effectors_raw.py` (`cv_r2_models`, `_models`, section 3 of `_analyse`).

## 5. Sensitivity

![sensitivity](figures/stage2/sensitivity.png)

- **Side camera instead of bottom** (effector set). NE: 0.52 vs 0.51 all time; 0.45 vs 0.45 outside bouts. Every
  mouse is within 0.05. DA: 0.26 vs 0.30 all time (side lower in 12/13 mice); 0.02 vs 0.03 outside bouts. Inside
  bouts the side camera gives higher r for both (DA +0.05, 9/13 mice; NE +0.05, 7/7). No conclusion changes.
- **Peak r and its lag instead of zero-lag r.** Over all time, peak r is close to r0 (DA–NE 0.217 vs 0.209; NE–ME
  0.575 vs 0.529, peak at +0.10 s, NE later). But in sessions or masks where the coupling is weak, peak r picks the
  largest |r| within ±3 s and can **flip sign**:
  - DA–NE: 6/127 sessions all time; 44/127 inside bouts; 38/127 outside;
  - DA–ME: 180/392 fits inside bouts, 87/392 outside;
  - lags of ≥ 0.5 s in 75/127 DA–NE sessions outside bouts.

  **Peak lags in these cases are not interpretable**, so this stage reports zero-lag r. The cross-correlation curves
  are shown once (top right): every all-time curve peaks within about 0.1 s of zero.

## 6. Supporting findings

![opposite hemisphere](figures/stage2/supp_opposite_hemisphere.png)
![transients](figures/stage2/supp_transients.png)
![go-cue check](figures/stage2/supp_gocue_check.png)

- **Opposite hemisphere (M-17).** 50 sessions, 5 mice with lateral-NAc DA on both sides and PL NE. DA from the NAc on
  the NE fiber's side vs the other side:
  - DA×NE zero-lag r: 0.200 vs 0.216 (same > opposite in 1/5 mice, p 0.44);
  - DA×NE coherence − null: 0.049 vs 0.046;
  - DA×ME r: 0.307 vs 0.311 (38 sessions).

  The two NAc DA signals correlate at r 0.88–0.94 per mouse. **No same-hemisphere advantage was detected in 5 mice.**
  With 5 mice the smallest Wilcoxon p is 0.0625, so this is a lack of difference, not a test of equality, and one mouse
  (816212) differs a lot between same and opposite side. *Else:* the two NAc DA signals are nearly the same signal
  (r 0.88–0.94), so same and opposite could hardly differ whatever the anatomy.
- **Transients (M-5).** 127 sessions, 10 mice. Large (≥ 2 z) transients:
  - rate: DA 9.1/min, NE 25.7/min;
  - fraction without a ≥ 1 z partner within ±0.5 s: DA 0.15 (chance 0.29); NE 0.59 (chance 0.70);
  - chance-corrected coupling: DA → NE 0.46, NE → DA 0.16 (10/10 mice);
  - NE comes after DA by 0.09 s on average (centre of the excess, 10/10 mice, SEM 0.01 s). This is under two 50 ms
    samples, both signals are filtered at 3 Hz, and the two indicators have different kinetics, so it is not a
    neural delay. At the go cue the order is the other way: NE reaches half its peak 20 ms before DA (stage 1,
    section 8). Different events give different orders, and the filter limits (stage 1, section 8) make neither
    a statement about which signal leads.

  ME is higher around shared than solo transients (DA −0.32, NE −0.37 SD solo minus shared, 0/10 mice the other way;
  106 sessions with ME). So most DA transients have an NE partner, many NE transients do not, and shared transients
  come with more movement. *Else:* transient detection depends on threshold (the sweep, `tr_threshold_sweep.csv`,
  keeps the order) and on each signal's noise level.
- **Go-cue check (M-14).** Outside lick bouts, DA × ME has a small biphasic cross-correlation: a dip at about
  +0.25 s and a peak of about 0.10 at +0.65 to +0.70 s (50 ms samples, smoothed curve). Peak − null is 0.125 for bottom ME (13/13 mice). Removing every cue
  period (go cue −0.5 to +3 s) leaves it in place (0.136), so **the go cue does not make it**. NE × ME is unchanged
  (peak r 0.48–0.50 at +0.10 s, a lag that indicator kinetics alone could give). *Else:* the 3 Hz zero-phase filter on dF/F can ring; movement after drinking and
  grooming remain in the mask.

## Equivalence with the old code

`docs/dane_reorg/equiv_signal_relations.py` runs each old module on `DANE_bilateral` and the new entry points with
`LEGACY` settings. It then compares every numeric table column by column (`equiv_signal_relations.csv`, 446
columns):

| old code | tables (columns) | max abs difference | tables passing at 1e-10 |
|---|---|---|---|
| M-4 `analysis/signal_correlation.py` | 12 distinct tables, 14 comparisons (102 columns) | 4.2e-10 (`coh_null` only); all else ≤ 1e-16 | 12 of 14 (100 of 102 columns) |
| M-14 `docs/dane_ports/m14_effectors_raw.py` §1–2 | 5 (39) | 1.1e-16 | all |
| M-14 go-cue check `docs/dane_ports/m14_gocue_check.py` | 2 (20) | 1.1e-16 | all |
| M-17 `docs/dane_ports/m17_contralateral_raw.py` | 7 (184) | 4.4e-16 | all |
| M-5 `analysis/transients.py` | 16 (101) | 0 | all |

The two columns above 1e-10 are M-4's `coh_null` (per-session median of the coherence shift null) in
`sessions_da_ne` and `sessions_pairs`. This is not a code difference. M-4 keeps the null as float32, and its CSV holds
that value as 8-digit text; the new parquet holds the same float32 exactly. Written the same way they are equal (rows
"coh_null as float32 text", difference 0). `coh_effect`, `p_coh` and `z_coh`, which use the same null, pass. The
tolerance was not changed.

Not compared: figure-only intermediates (M-5 peak traces and lag histogram, M-14 `curves.pkl`), and M-14 §3
(regression, not part of this stage). The M-5 schematic panel was not ported.

## Old default vs new default (headline numbers)

`docs/dane_reorg/equiv_signal_relations_defaults.csv`. The "old" column is the old code's own default run. The defaults
that changed are:

- movement pairs on the site rule (was the pair rule);
- ME gaps cropped (were filled with the mean);
- the stored-rows grid of all channels;
- a random-number generator per session (was one serial generator);
- lick rate as a pair, and the inside/outside masks;
- FFT coherence (equal to scipy's to 1e-16);
- float64 traces in the effector section.

| headline | old (mice, n) | new (mice, n) |
|---|---|---|
| DA–NE r0 | 0.209 (10, 127) | 0.209 (10, 127) |
| DA–NE coherence − null | 0.048 | 0.048 |
| DA–ME r0 | 0.306 (10, 106 sessions) | 0.297 (15, 392 fits) |
| DA–ME coherence − null | 0.113 | 0.115 |
| NE–ME r0 | 0.528 (10, 106) | 0.529 (9, 111) |
| NE–ME coherence − null | 0.276 | 0.274 |
| DA × lick / bottom r0, effector set (all, in, out) | 0.510, 0.316; 0.297, 0.107, 0.030 | identical |
| NE × lick / bottom r0, effector set (all, in, out) | 0.315, 0.074; 0.514, 0.274, 0.445 | identical |
| M-17 same − opposite, DA×NE r0 / coherence − null | −0.016 / 0.0026 | −0.016 / 0.0025 |
| M-5 solo fraction DA / NE | 0.147 / 0.588 | 0.147 / 0.588 |
| M-5 chance solo DA / NE; transient lag | 0.288 / 0.704; 0.096 s | 0.288 / 0.704; 0.093 s |

The new default moves no headline by more than 0.01. The site rule adds 5 DA mice and drops one NE mouse (PL sites
need ≥ 5 ME sessions). Nulls (p, chance levels) move slightly with the generator.

## Step reports this draws on

`docs/dane_ports/m4_signal_correlation.md`, `m14_effectors_raw.md` (with its 2026-12-09 go-cue check),
`m17_contralateral_raw.md`, `m5_transients.md`; plan `docs/dane_consolidation.md`, stage 2.

## Choices I made

- **Two rules side by side.** DA–NE uses the pair rule (same-side DA and NE in one session). Signal × movement uses
  the site rule, as the README's defaults ask. Alternative: everything on the pair rule (old M-4). This changes the DA
  mice (10 → 15) and NE mice (10 → 9) but no headline by more than 0.01.
- **ME gaps cropped**, not filled with the session mean (M-14's way, not M-4's). It matters little here: no session
  has an internal gap, and cropping removes only the first 149.5 s of `818580_2025-11-17` (no ME there). Filling would
  add a flat stretch that lowers r slightly in that session.
- **Licks unfiltered** (every lickometer event; no 40 ms refractory). Stages 1 and 3 to 6 filter them. Alternative:
  filter here too; it removes 1.7 % of licks, mostly double detections of one lick, and is unlikely to move any r by
  more than a few thousandths.
- **Coherence for all time only.** Welch segments are 51 s and bouts last seconds, so there is no inside/outside
  coherence. Alternative: short segments (≤ 2.5 s) in the masks, which lose the < 0.4 Hz range where most coherence is.
- **Lick rate outside bouts is not reported**: it is 0 there by construction.
- **Outside = more than 0.5 s from a bout**, so the guard is in neither mask (M-14). Alternative: outside = not
  inside. That would put pre-lick movement in "outside" and likely raise DA × ME there.
- **One random-number generator per session** (seeded by seed, mouse, date), so a session's null does not depend on
  which other sessions are selected. `LEGACY` keeps M-4's serial generator and M-17's index seeds for the
  equivalence.
- **Two new shared files.** `shared/coupling.py` (shift nulls, masked circular r, FFT coherence, lick rate, bout
  masks) and `shared/movement_traces.py` (camera usability, loading, effector selection). Stage 3 needs the lick rate,
  bout masks and effector loading too. Old modules keep their own copies.
- **Figures** recomputed once per entry point; example session `800886_2025-09-03` (M-4's).
- **Colours (2026-12-12 fix round).** Signals keep `shared/style.py`'s colours: DA blue, NE vermillion, ME (bottom
  frame) dark grey, lick rate green. Pairs no longer borrow a signal colour: DA–NE black, DA–ME olive, NE–ME purple,
  DA–lick rate yellow, NE–lick rate brown, ME–lick rate wine; the legends of the coherence and cross-correlation panels
  name them. Movement traces: whisker pad pink, side whole frame mid grey, bottom whole frame dark grey. Masks in
  `effectors.png`: all time dark filled, inside bouts grey filled, outside bouts grey open. Go-cue check: outside
  bouts thick grey, outside bouts and cue periods black, outside cue periods black dashed. Sign flips in
  `sensitivity.png` are black (other units light grey). Transient contexts: rewarded orange, unrewarded grey. No
  number changes. Final round (2026-12-12): the five mice of `supp_opposite_hemisphere.png` are green, pink, black,
  brown and olive (`MOUSE_HUES` in `signal_relations_supp.py`), no longer blue and vermillion; the figure was redrawn
  from the stored tables (`opp_per_animal.csv`, `opp_per_session.csv`), with no rerun.
- **Run time** goes to `run_info.json`, not `settings.json`, so `settings.json` is the same between runs.
  Rerun with defaults on 2026-12-12: all 21 main and 32 supporting tables equal the 2026-12-11 run, and no default
  changed, so `equiv_signal_relations_defaults.csv` gains no rows and the equivalence was not rerun (only plotting
  and `main` changed).
