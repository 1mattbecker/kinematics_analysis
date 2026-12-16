# Stage 1: what DA, NE and movement look like

> **Rerun 2026-12-17 (I-5, branch `remote/dane-r-rerun`)** from the integrated `remote/dane-movement`, default settings: main 606 s + supporting 373 s. Of the 81 stored tables 70 are identical and 11 (`context_*`, `counts`, `headline`, `sections`) gained the A-2 no-movement rows with every old row unchanged; 25 new tables (A-2), equal to the builder's run (`docs/dane_reorg/compare_rerun_2026_12_17.csv`). Figures unchanged (byte-identical). The numbers below stand.

_2026-12-10; defaults for instructed lick bouts changed 2026-12-12 (section 3b); section 3 (task vs between-trial events) added 2026-12-14; section 3c (matched controls without an ME onset or lick) added 2026-12-15, revised 2026-12-16. Entry point `code/dane/analysis/signals_overview.py` (primary and sensitivity sections) and
`analysis/signals_overview_supp.py` (supporting sections); figure script `code/dane/fig/fig_signals_overview.py`.
Outputs in `/root/capsule/scratch/dane/reorg/signals_overview/` (supporting: `supp/`); figures also in
`docs/dane_results/figures/stage1/`._

## The signals, in one paragraph

Mice are head-fixed and do a two-spout foraging task. A go cue (a tone) starts each trial. The mouse licks one spout
(the choice), and the choice is rewarded with water or not. Three signals are recorded at the same time:

- **DA**: dopamine release in lateral nucleus accumbens (dLight, fiber photometry).
- **NE**: activity of locus coeruleus axons in prelimbic cortex (axonal GCaMP, fiber photometry). NE here means
  "the LC axon signal", not a measured NE concentration.
- **ME** (motion energy): how much the image of the mouse changes from frame to frame. Bottom camera by default, 500 Hz,
  on a 20 Hz grid for the main sections. Scale: standard deviations above the session's floor (1st percentile).

Photometry is 20 Hz and z-scored per session. It is low-pass filtered (3 Hz, forwards and backwards) by the
acquisition pipeline before we see it. Each animal counts once: trials -> session -> site (one fiber) -> animal; tests
are Wilcoxon signed-rank over animals.

Terms used below. A **lick** is a lickometer event after a 40 ms refractory filter (the choice lick is always kept).
A **lick bout** is a run of licks less than 0.7 s apart. An **ME onset** is an upward crossing of 2.5 SD by the
bottom-camera ME, averaged onto a 100 Hz grid and z-scored over the session (the z-score, not the floor scale),
that stays above 2.5 SD for at least 30 ms; at most one onset per 0.5 s (`ME_ONSET_KW` in
`shared/motion_energy.py`). The same rule gives the ME onsets of stages 3 and 6.

## Answer in brief

1. **All three signals rise at the go cue, the same on rewarded and unrewarded trials, until the choice. After the
   choice they split.** Rewarded − unrewarded, 0–2 s after the choice: DA 1.28 z (15/15 mice), NE 0.44 z (9/9),
   ME 0.93 SD (15/15); 258 sessions, NE 106 (section 2).
2. **NE rises with every kind of movement; DA rises with the cue and the outcome, not with licking between
   trials.** The cue alone (no-response trials, from the go cue): DA +0.51 z (15/15), NE +0.51 z (9/9); unrewarded
   DA +0.80, rewarded +2.13. Between trials, NE +0.39 to +0.56 z at lick bouts and ME onsets with and without
   licking (9/9 each); DA −0.02 (lick bouts, 7/15, p 0.93), −0.05 (ME onsets with licking, 6/15, p 0.42), +0.09
   (ME onsets without licking, 14/15). At a lick bout between trials DA rises briefly (about 0.2 z at the onset)
   and dips (about −0.25 z at 0.5 s), which the 0–1 s window averages away (section 3).
   Against time-matched controls without an ME onset or lick (section 3c), NE's between-trial movement responses
   stay +0.39 to +0.64 z (9/9) under both exclusion windows; DA's net response to between-trial movement is under
   0.1 z and its significance depends on the control window (lick bout −0.075, p 0.018 against −0.055, p 0.055; ME
   onset without licking +0.039, p 0.083 against +0.056, p 0.015).
3. **After a reward the mouse keeps moving**: ME 0.5–2 s after the choice is +1.05 SD higher than after no reward
   (15/15). Before the outcome ME follows the chosen side's value only weakly (r +0.12 with Q_chosen at −2…−1 s,
   15/15 mice, 251 sessions) (sections 4 and 5).
4. **Timing limits** (section 8): onsets cannot be read through the 3 Hz zero-phase filter; half-rise times hold
   to within 15 ms; peaks come about 30 ms late; samples are 50 ms apart.

What else could explain it: rewarded trials have more and longer licking, so part of the outcome difference in
DA and NE is movement-locked (stages 3 and 4 take this apart); a fibre motion artefact that follows body movement
would also look like "NE rises with movement". The isosbestic control (A-1, `iso_control.md`) excludes, for NE, a
shared artefact larger than 4.8 % of the rewarded-cue response and 8.4 % of the response at ME onsets without licking
(2.6 % of the slope on ME); for DA the 415 nm channel is not a clean control (dLight's 415 nm signal is not isosbestic
and carries inverted DA), and DA's Iso shows no response at the go cue or the between-trial events (p 0.06–0.76).

## n at every filter

| Step | Sessions | Sites | Mice | Trials |
|---|---|---|---|---|
| DANE_bilateral session table | 296 | | 15 | 143,839 (S-4 trial table) |
| with usable bottom-camera ME (only these count for a site) | 258 | | 15 | 125,439 |
| site rule: candidate sites (mouse x channel, incl. ME) | | 55 | 15 | |
| dropped: fewer than 5 sessions (809487 PL(R) 1; 809491 latNAcc(L) 2; 815334 PL(L) 4, PL(R) 4) | | -4 | | |
| sites kept: NE (PL) / DA (latNAcc) / medNAcc / ME | 106 / 258 / 54 / 258 | 10 / 24 / 2 / 15 | 9 / 15 / 2 / 15 | |
| trials: responded / - auto water / - trial after auto water / kept | | | | 134,512 / 1,161 / 1,094 / 132,257 (all sessions) |
| kept trials in the site-rule sessions | 258 | | 15 | 115,123 |
| licks removed by the 40 ms refractory filter (site-rule sessions) | 258 | | | 18,309 |
| RPE groups: sessions with flat RPE or `poor_model_fit` dropped; trials before the first reward dropped | -7 | | | -3,017; -697 |
| instructed lick bouts (start <= 2 s after a go cue) / on auto-water trials (dropped) / analysed (not the "kept" rule above: the trial after auto water stays) | 258 / 223 / 258 | | 15 | 122,650 / -1,077 / 121,573 |
| movement kinds, events (sessions with >= 3 events enter): instructed rewarded / instructed unrewarded / uninstructed bout / movement without licking | 258 / 258 / 258 / 251 | | | 55,879 / 65,694 / 112,943 / 18,417 |
| no-movement controls (section 3c): grid times / between trials / no ME onset or lick in −1 to +1 s / matched to ME onsets without licking | 258 / 258 / 258 / 256 | | 15 | 11,353,577 / 5,410,613 / 5,050,824 / 18,312 of 18,417 |
| the same with the alt window −2 to +3 s | 258 / 258 / 258 / 256 | | 15 | 11,353,577 / 5,410,613 / 2,179,769 / 16,415 of 18,417 |
| ME-only sections: ME table / with trial tables / bottom usable / side usable | 300 / 294 / 258 / 231 | | 15 / 15 / 15 / 14 | |
| ME by outcome, bottom: trials -> responded -> - auto water -> rewarded / unrewarded | 258 | | 15 | 125,439 -> 117,111 -> -1,026 -> 54,550 / 61,535 |
| ME vs Q_chosen, bottom: sessions with >= 100 complete responded trials | 251 (-7) | | 15 | 113,994 |
| ME vs Q_chosen, side: the same | 225 (-6) | | 14 | 103,206 |
| cue zoom (500 Hz ME): sessions / kept / no response / responded but not kept (dropped) | 258 | 36 | 15 | 115,123 / 8,328 / 1,988 |
| cue zoom, NE / DA sessions | 106 / 258 | 10 / 24 | 9 / 15 | kept 47,887 / 115,123 |
| Rachel check: 3-channel asset, pair rule | 36 | | 3 | 15,764 responded (trace-by-trace comparison); 15,624 without the 140 extra-water trials (by-outcome traces) |

Full tables: `counts.csv` and `supp/counts.csv`.

## 1. One session (primary) — `fig_example_session.png`

![example session](figures/stage1/fig_example_session.png)

Sixty seconds of session 818586_2026-01-20, eight trials (two rewarded). Raw observation: at every go cue ME jumps
within one frame of the 20 Hz grid and stays high while the mouse licks; DA rises sharply after each cue; NE rises at
each cue too, but it also fluctuates by about 2 z between trials, when the mouse is not licking. ME onsets outside
licking (pink ticks) are rare in this stretch.

What else could explain it: one session is chosen by eye; the between-trial NE fluctuations may be movement the
bottom camera does not see.

## 2. DA, NE and ME around the go cue and the choice, by outcome (primary) — `fig_task_traces.png`

![task traces](figures/stage1/fig_task_traces.png)

Kept trials, each trace cut at the next go cue, on the unsubtracted signal (no baseline removed). Mean of 0–2 s after the
event, mean ± SEM over mice:

| Signal (mice) | Go cue: rewarded | unrewarded | rewarded − unrewarded | Choice: rewarded | unrewarded | rewarded − unrewarded |
|---|---|---|---|---|---|---|
| DA (15) | 1.26 ± 0.04 z | 0.03 ± 0.04 (p = 0.45) | 1.23 ± 0.04 (15/15, p = 6e-5) | 1.16 ± 0.04 | −0.11 ± 0.04 | 1.28 ± 0.05 (15/15) |
| NE (9) | 0.72 ± 0.08 | 0.34 ± 0.07 | 0.38 ± 0.03 (9/9, p = 0.004) | 0.69 ± 0.09 | 0.25 ± 0.07 | 0.44 ± 0.04 (9/9) |
| ME (15) | 2.14 ± 0.05 | 1.31 ± 0.07 | 0.83 ± 0.05 (15/15) | 2.10 ± 0.06 | 1.17 ± 0.06 | 0.93 ± 0.05 (15/15) |

Raw observation: all three rise at the go cue, before the outcome is known, and are the same for rewarded and
unrewarded trials up to the choice. After the choice they split. DA on unrewarded trials falls below its pre-cue level
(dip to about −0.55 z at 1 s); on rewarded trials it rises to about 2.8 z at 0.35 s. NE peaks at about 1.2 z in both and
decays more slowly after a reward. ME stays high for about 2 s after a reward (the mouse keeps licking) and falls
within about 0.5 s without one; it stays above the level after no reward, smaller, for at least 10 s (stage 6 T5,
traces to 10 s cut at the next go cue: +0.18 SD at 5–10 s, 14/15).

Description: the first response to the cue is shared by all three signals; outcome then changes DA most, and ME and NE
in the same direction.

What else could explain it: rewarded trials have more licking for longer (ME), so the NE and DA difference after the
outcome could be partly movement-locked; the go-cue window 0–2 s contains the choice, so "go cue" and "choice" numbers
are not independent. Supporting: the same traces split by Q_chosen third (`fig_task_traces_rpe.png`; 7 sessions out,
697 trials before the first reward out; Rachel's PSTH plot). On the unsubtracted signal the thirds differ mostly before
the choice: DA's pre-choice level rises with Q_chosen (by ~0.35–0.4 z from lowest to highest third), and the peaks near
the choice follow the same order, so these traces should not be read as RPE coding without the pre-choice level (stage 4).

## 3. Task and between-trial events (primary) — `fig_movement_contexts.png`, `fig_context_timing.png`

![movement contexts](figures/stage1/fig_movement_contexts.png)

Six kinds of event, the same response as section 3b (mean 0–1 s minus mean −1 to −0.2 s):

- **Task**, aligned to the go cue, baseline before the cue: rewarded, unrewarded and no-response trials
  (auto-water trials dropped). No-response trials give the cue alone.
- **Between trials** (the stage 1 ITI rule: more than 2 s after the preceding go cue, before the next one): lick
  bouts (section 3b's "lick bout outside a trial", aligned to the first lick); ME onsets with licking (an ME onset
  more than 2 s after a go cue, outside outcome and ignored-cue windows, with a lick from −0.5 to +1 s, every such
  lick from a between-trial bout, so ME inside a reward bout that runs past 2 s is out); ME onsets without
  licking (section 3b's "movement without licking", unchanged).

In the figure each signal's task row and between-trial row share one y range. 258 sessions, 15 mice (NE 9 mice,
106 sessions); a session enters a kind with at least 3 events. Site rule, session -> site -> mouse:

| Event kind | events (sessions) | DA (15 mice) | NE (9) | ME (15) |
|---|---|---|---|---|
| task: rewarded | 54,405 (258) | 2.13 ± 0.08 (15/15) | 1.13 ± 0.09 (9/9) | 1.56 ± 0.07 (15/15) |
| task: unrewarded | 61,360 (258) | 0.80 ± 0.07 (15/15) | 0.94 ± 0.10 (9/9) | 1.08 ± 0.11 (15/15) |
| task: no response | 8,051 (202) | 0.51 ± 0.06 (15/15) | 0.51 ± 0.10 (9/9) | 0.24 ± 0.07 (11/15, p 0.004) |
| between trials: lick bout | 112,943 (258) | −0.02 ± 0.03 (7/15, p 0.93) | 0.44 ± 0.05 (9/9) | 0.51 ± 0.04 (15/15) |
| between trials: ME onset with licking | 9,027 (255) | −0.05 ± 0.05 (6/15, p 0.42) | 0.56 ± 0.07 (9/9) | 0.96 ± 0.07 (15/15) |
| between trials: ME onset without licking | 18,417 (251) | 0.09 ± 0.02 (14/15, p 0.001) | 0.39 ± 0.09 (9/9) | 0.46 ± 0.07 (15/15) |

Raw observations:

- The cue alone gives DA 0.51 z; the unrewarded outcome adds about 0.3 z to it, reward about 1.6 z. Section 3b's
  "unrewarded trial licking" (0.44 z, measured 0–1 s from the bout) was mostly the cue response.
- NE rises at every movement between trials by about as much as at the cue on no-response trials.
- DA at a lick bout between trials has two phases: a brief rise to about 0.2 z at the onset and a dip to about
  −0.25 z at 0.5 s; ME onsets with licking show a smaller version, ME onsets without licking the dip only. The
  0–1 s window averages the two phases to about zero. DA also rises 1–3 s after between-trial events.
- Between-trial events come a median 4.7–6.1 s after the last outcome and 10.5–13.4 s after the last reward;
  42–48 % come within 10 s of a reward (`fig_context_timing.png`), while DA's reward tail (τ ≈ 6.6 s, stage 6)
  is still falling. DA before between-trial lick bouts falls from −2 s to −0.5 s.

*Else:* the rise at the bout onset may partly be the 3 Hz filter spreading the response earlier (a brief event
reaches 10 % of its peak about 140 ms early, section 8); the falling reward tail lowers the baseline of
between-trial events and so pushes their response down; the late rise is probably the next go cue (traces are not
cut there); the dip could be an outcome-like response to licking a dry spout, or filter and indicator kinetics.
Not tested here: phase windows (for example 0–0.3 s and 0.3–0.8 s), cutting traces at the next go cue, a split by
time since the last reward.

## 3c. Between trials: matched controls without an ME onset or lick (primary, added 2026-12-15, A-2; revised 2026-12-16 after the independent check) — `fig_nomove_match.png`, `fig_nomove_diff.png`

![no-onset-or-lick match](figures/stage1/fig_nomove_match.png)
![ITI minus control](figures/stage1/fig_nomove_diff.png)

A fourth between-trial type, the control ("ITI: no movement" in the tables, "no onset or lick" in the figures):
times between trials with **no ME onset and no lick** nearby, matched per session to the ME onsets without licking.
Why: DA's baseline drifts for seconds after an outcome, so an ITI response is set against a time-matched moment at
which no movement starts. It is **not stillness** (see "What the control is" below). Independent check:
`docs/dane_reorg/check_no_movement.md` (all numbers reproduced).

Definition (`Settings.nomove_*`). Candidate times on a 0.1 s grid over the event span; kept if they follow the ITI
rule (more than 2 s after the preceding go cue, before the next one, and `label_context` "quiet", as the ME onsets
without licking) and have no ME onset and no lick inside the exclusion window. Each ME onset without licking (in a
seeded random order) takes the nearest free candidate in standardized (log time since the last outcome, time in
session) (per-session SD of the candidates; exact on whether a previous outcome exists), caliper 0.2 SD; controls of a
session at least 2 s apart. **Two exclusion windows are computed and stored side by side**:

- **default, −1 to +1 s** (`nomove_win`, Matt's specification): the span every ITI response is measured over
  (baseline −1 to −0.2 s, response 0–1 s), and also the lick-free span of the ME onsets without licking
  (`label_context` ±1 s together with `lick_win` −0.5 to +1 s);
- **alt, −2 to +3 s** (`nomove_win_alt`): the displayed span. The independent check and the orchestrating session
  recommend it as the default; Matt has not decided. Setting `nomove_win=(-2.0, 3.0)` makes it the default.

In the default, lick bouts and ME onsets with licking are compared with the controls matched to the ME onsets
without licking (they come later after the outcome: medians 6.1 and 5.5 s against 4.7 s). Controls matched to each
type's own events give the same numbers (sensitivity below: DA lick bout − control −0.078 against −0.075).

| Step | default −1 to +1 s: sessions / mice / n | alt −2 to +3 s: sessions / mice / n |
|---|---|---|
| grid times over the event span (0.1 s) | 258 / 15 / 11,353,577 | the same |
| between trials (ITI rule, quiet context) | 258 / 15 / 5,410,613 | the same |
| no ME onset and no lick in the window | 258 / 15 / 5,050,824 | 258 / 15 / 2,179,769 |
| targets: ME onsets without licking | 256 / 15 / 18,417 (99 before any outcome) | the same |
| matched (caliper 0.2 SD, ≥ 2 s apart) | 256 / 15 / 18,312 | 256 / 15 / 16,415 |
| sessions with fewer controls than targets (kept as they are) | 57 / 14 / 105 unmatched | 204 / 15 / 2,002 unmatched |
| entering the panels (≥ 3 controls) | 251 / 15 / 18,312 | 248 / 15 / 16,415 |

Unmatched targets per mouse and session: `context_nomove_unmatched`. With the alt window every mouse loses some
(14 of 2,195 to 335 of 2,871 targets; most, 238 of 640 = 37 %, in 818580); the unmatched targets come earlier after the
outcome (quartiles 1.8 / 4.2 / 8.0 s against 3.3 / 4.7 / 7.5 s for all targets).

**Match quality, matched variables:** median distance 0.016 SD (default; max 0.199) and 0.030 SD (alt; max 0.200).
Time since the last outcome, quartiles 3.3 / 4.7 / 7.5 s for targets and controls (alt 3.4 / 4.75 / 7.4); time in
session, medians 2,366 / 2,369 s (alt 2,379 / 2,383 s).

**Imbalance on variables not matched** (`context_nomove_balance`; matched pairs; pre-event level = mean −2 to −1 s,
session -> site -> mouse, Wilcoxon on the difference):

| Variable | default: targets / controls | alt: targets / controls |
|---|---|---|
| last finished trial rewarded / unrewarded / no response (% of events) | 41.5 / 47.4 / 11.1 against 30.7 / 58.2 / 11.0 | 42.7 / 45.8 / 11.5 against 22.6 / 65.0 / 12.4 |
| rewarded share, mouse mean | 0.431 / 0.315 (14/15, p 4e-4) | 0.443 / 0.212 (15/15, p 1e-4) |
| time since the last lick, median | 2.98 / 3.39 s | 3.06 / 3.73 s |
| pre-event DA (z) | −0.148 / −0.204 (diff +0.055, 10/15, p 0.33) | −0.174 / −0.309 (+0.135, 11/15, p 0.007) |
| pre-event NE (z) | +0.304 / +0.028 (+0.277, 9/9, p 0.004) | +0.288 / −0.163 (+0.451, 9/9, p 0.004) |
| pre-event ME (SD above floor) | 1.575 / 1.108 (+0.468, 15/15, p 1e-4) | 1.558 / 0.827 (+0.731, 15/15, p 1e-4) |

Movement onsets follow a period of raised ME and NE, so the pre-event level cannot be matched without removing the
events of interest; this is why every response is baseline-subtracted (0–1 s minus −1 to −0.2 s). Moments with no
movement nearby come more often after an unrewarded trial (the mouse licks and moves more after a reward), and more
so with the wider window. Exact matching on the last trial's type is a sensitivity row below.

**What the control is** (`context_nomove_me_check`, `context_me_level_animal`): ME around the controls (floor scale,
mean −1 to +1 s, per mouse) is 0.79 ± 0.05 SD above the floor (default) and 0.67 ± 0.05 (alt), against the session's
mean over all samples 1.04 ± 0.03 and the ITI events (lick bout 1.30, ME onset without licking 1.89, with licking
2.62). Within its session the control's ME sits at the 55th percentile (IQR 42–64; alt 53rd, IQR 38–61), the targets'
at the 71st. 14.7 % of default control windows hold a 20 Hz ME sample above the session mean + 2.5 SD without an onset
(28.1 % when an ME onset lies in −3 to −1 s, 10.2 % otherwise; the check, which counted slightly differently, gives
14.1 / 27.7 / 9.5 %); alt 8.1 % (10.7 / 7.6 %); targets 89 %. So the control means "no ME onset and no lick", a
trough in an average stretch, not stillness. Grooming was not tested (no paw keypoints used).

**Responses** (mean 0–1 s minus −1 to −0.2 s; session -> site -> mouse; Wilcoxon over mice). Minus control: per
session, event type − control (sessions with both), then site -> mouse:

| | DA (15 mice) | NE (9) | ME (15) |
|---|---|---|---|
| control, default −1 to +1 s | +0.053 ± 0.011 (14/15, p 0.001) | −0.083 ± 0.030 (2/9, p 0.04) | −0.101 ± 0.027 (2/15, p 0.002) |
| control, alt −2 to +3 s | +0.034 ± 0.010 (12/15, p 0.004) | +0.002 ± 0.034 (5/9, p 1.0) | −0.010 ± 0.026 (8/15, p 0.98) |
| lick bout | −0.022 (7/15, p 0.93) | +0.444 (9/9, p 0.004) | +0.511 (15/15) |
| lick bout − control, default | −0.075 ± 0.029 (3/15, p 0.018) | +0.524 ± 0.062 (9/9, p 0.004) | +0.613 (15/15) |
| lick bout − control, alt | −0.055 ± 0.026 (5/15, p 0.055) | +0.439 ± 0.061 (9/9, p 0.004) | +0.523 (15/15) |
| ME onset with licking | −0.047 (6/15, p 0.42) | +0.559 (9/9, p 0.004) | +0.956 (15/15) |
| ME onset with licking − control, default | −0.100 ± 0.046 (4/15, p 0.064) | +0.642 ± 0.072 (9/9, p 0.004) | +1.030 (15/15) |
| ME onset with licking − control, alt | −0.082 ± 0.043 (5/15, p 0.073) | +0.557 ± 0.069 (9/9, p 0.004) | +0.942 (15/15) |
| ME onset without licking | +0.092 (14/15, p 0.001) | +0.394 (9/9, p 0.004) | +0.459 (15/15) |
| ME onset without licking − control, default | +0.039 ± 0.025 (12/15, p 0.083) | +0.477 ± 0.080 (9/9, p 0.004) | +0.560 (15/15) |
| ME onset without licking − control, alt | +0.056 ± 0.019 (13/15, p 0.015) | +0.392 ± 0.078 (9/9, p 0.004) | +0.480 (14/15, p 1e-4) |

Raw observations, each true under both windows:

- **NE** rises at every between-trial movement type against either control: +0.39 to +0.64 z, 9/9 mice, p 0.004.
- **DA's net response to between-trial movement is under 0.1 z, and whether it is significant depends on the control
  window**: lick bout − control −0.075 (p 0.018) with the default against −0.055 (p 0.055) with the alt window; ME onset
  without licking − control +0.039 (p 0.083) against +0.056 (p 0.015). Signs agree between the windows.
- **DA at the controls** (`context_nomove_da_cells`; last finished trial × tercile of time since the outcome,
  1.5–3.8 / 3.8–6.1 / > 6.1 s; session -> site -> mouse): about +0.11 in the first tercile after both rewarded
  (+0.115, 11/15, p 0.02) and unrewarded trials (+0.109, 13/15, p 3e-4), flat later (−0.03 to +0.03, p > 0.13). After a
  no-response trial (all in the third tercile) −0.006 (8/15, p 0.80); the check's +0.052 is the per-mouse mean over
  controls pooled across sessions and sites, and on the check's own rows this module's session -> site -> mouse
  aggregation also gives −0.006. The pooled +0.05 is the early recovery after an outcome (from the omission dip, or
  from the undershoot after the reward response); unrewarded trials make up 58 % of the controls (47 % of targets).
  Alt window: first tercile +0.081 (rewarded, p 0.12) and +0.109 (unrewarded, p 3e-4); later rewarded cells −0.066 and
  −0.069 (p 0.02, 0.05).

*Else:* the control's ME and NE dip in the default window comes from the decay of an **earlier** movement (an onset or
lick at −2 to −1 s), not from movement resuming after +1 s: dropping controls with an onset or lick in −2 to −1 s turns
the dip positive (ME +0.055, NE +0.053), dropping those with one in +1 to +3 s makes it larger (ME −0.173, NE −0.134),
and it is gone only with both sides excluded (post hoc table in the sensitivity subsection; the alt window does this
with re-matching). This dip enters the NE and ME event − control differences of the default; the alt window removes
it. The DA differences could still carry the unmatched last-trial type and pre-event levels above; matching exactly on
the last trial's type does not change them (sensitivity). Not tested: grooming, the site-level numbers (in
`context_numbers`).

### 3c sensitivity: other matching rules (section `nomove_sensitivity`) — `fig_nomove_sensitivity.png`

![no-movement sensitivity](figures/stage1/fig_nomove_sensitivity.png)

The default above is unchanged (Matt's specification; −2 to +3 s preferred by the check, kept as the alt window). Five variants (`Settings.nomove_variants`), each against the
same events; the "default" row of this section reproduces section 3c exactly (difference 0.0):

1. **Exclusion −2 to +3 s** (the displayed span) instead of −1 to +1 s.
2. **Exact last outcome type**: also matched exactly on the type of the last finished trial (rewarded / unrewarded /
   no response; a responded trial finishes at its outcome, an ignored one at its go cue).
3. **Own-matched controls**: lick bouts and ME onsets with licking each matched to their own controls (same variables),
   instead of reusing the controls of the ME onsets without licking.
4. **2 + 3 together.**
5. **Targets > 2 s after a go cue**: ME onsets without licking within 2 s after a go cue dropped (591 of 18,417; they
   fail the candidates' ITI rule), as events and as matching targets.

Counts (from `counts`, section `nomove_sensitivity`; 258 sessions, 15 mice read):

| Variant | Candidates | Targets | Matched (sessions with >= 3) | Unmatched (sessions, mice) |
|---|---|---|---|---|
| default | 5,050,824 | 18,417 | 18,312 (251) | 105 (57, 14) |
| exclusion −2 to +3 s | 2,179,769 | 18,417 | 16,415 (248) | 2,002 (204, 15) |
| exact last outcome type | 5,050,824 | 18,417 | 18,101 (251) | 316 (113, 14) |
| own-matched: lick bouts / ME onsets with licking / without | 5,050,824 | 112,943 / 9,027 / 18,417 | 80,010 (258) / 8,902 (255) / 18,310 (251) | 32,933 (151, 15) / 125 (24, 11) / 107 (54, 14) |
| exact type + own-matched: the same | 5,050,824 | 112,943 / 9,027 / 18,417 | 71,320 (258) / 8,554 (255) / 18,094 (251) | 41,623 (212, 15) / 473 (92, 15) / 323 (116, 14) |
| targets > 2 s after go cue | 5,050,824 | 17,826 | 17,791 (251) | 35 (19, 10) |

Lick bouts are dense (about 440 per session), so with controls 2 s apart 29–37 % of them find no control; each session
keeps the bouts' full response and the controls it has.

Event − matched control per mouse, mean (mice positive, Wilcoxon p); DA 15 mice, NE 9:

| Variant | DA lick bout − ctrl | DA ME onset licking − ctrl | DA ME onset no licking − ctrl | NE lick bout − ctrl | NE ME onset licking − ctrl | NE ME onset no licking − ctrl | control's own response DA / NE / ME |
|---|---|---|---|---|---|---|---|
| default | −0.075 (3/15, 0.018) | −0.100 (4/15, 0.064) | +0.039 (12/15, 0.083) | +0.52 (9/9, 0.004) | +0.64 (9/9, 0.004) | +0.48 (9/9, 0.004) | +0.053 (14/15) / −0.083 (2/9) / −0.101 (2/15) |
| exclusion −2 to +3 s | −0.055 (5/15, 0.055) | −0.082 (5/15, 0.073) | **+0.056 (13/15, 0.015)** | +0.44 (9/9, 0.004) | +0.56 (9/9, 0.004) | +0.39 (9/9, 0.004) | +0.034 (12/15, 0.004) / +0.002 (5/9, 1.0) / −0.010 (8/15, 0.98) |
| exact last outcome type | **−0.085 (3/15, 0.012)** | **−0.111 (4/15, 0.041)** | +0.028 (13/15, 0.073) | +0.58 (9/9, 0.004) | +0.70 (9/9, 0.004) | +0.54 (9/9, 0.004) | +0.064 (14/15) / −0.141 (1/9) / −0.169 (1/15) |
| own-matched | **−0.078 (6/15, 0.048)** | −0.108 (5/15, 0.064) | +0.039 (12/15, 0.073) | +0.50 (9/9, 0.004) | +0.61 (9/9, 0.004) | +0.48 (9/9, 0.004) | lick-bout control +0.055 / −0.055 / −0.041 |
| exact type + own-matched | −0.072 (5/15, 0.064) | −0.105 (5/15, 0.095) | +0.030 (13/15, 0.073) | +0.55 (9/9, 0.004) | +0.67 (9/9, 0.004) | +0.52 (9/9, 0.004) | lick-bout control +0.049 / −0.104 / −0.083 |
| targets > 2 s after go cue | **−0.073 (3/15, 0.030)** | −0.099 (4/15, 0.055) | +0.041 (12/15, 0.055) | +0.52 (9/9, 0.004) | +0.63 (9/9, 0.004) | +0.47 (9/9, 0.004) | +0.051 (14/15) / −0.075 (2/9) / −0.095 (2/15) |

Bold: p < 0.05. Uncorrected responses are the same in every variant (DA lick bout −0.022, 7/15; DA ME onset without
licking +0.092, 14/15, p 0.001), except +0.093 for the targets > 2 s variant. Full table: `nomove_sens_numbers`.

- **The control's ME and NE dip in the default window comes from the decay of an earlier movement.** Post hoc subsets
  of the default controls (no re-matching; `context_nomove_posthoc`; session -> site -> mouse, sessions with ≥ 3
  controls):

  | Subset of the default controls | controls | control DA | control NE | control ME | DA ME onset without licking − control | NE same |
  |---|---|---|---|---|---|---|
  | all (default) | 18,312 | +0.053 (14/15, p 0.001) | −0.083 (2/9, p 0.04) | −0.101 (2/15, p 0.002) | +0.039 (12/15, p 0.083) | +0.477 (9/9) |
  | post hoc: also no onset or lick in −2 to −1 s | 12,178 | +0.028 (12/15, p 0.083) | **+0.053** (8/9, p 0.027) | **+0.055** (12/15, p 0.005) | +0.060 (12/15, p 0.022) | +0.341 (9/9) |
  | post hoc: also none in +1 to +3 s | 9,114 | +0.054 (13/15, p 6e-4) | **−0.134** (2/9, p 0.027) | **−0.173** (2/15, p 6e-4) | +0.036 (11/15, p 0.095) | +0.525 (9/9) |
  | post hoc: also none in −2 to −1 s nor in +1 to +3 s | 5,828 | +0.032 (12/15, p 0.083) | +0.037 (5/9, p 0.43) | +0.028 (10/15, p 0.28) | +0.057 (11/15, p 0.018) | +0.354 (9/9) |

  Removing the controls just after an earlier movement turns the dip into a rise; removing those followed by a movement
  deepens it (it removes controls where ME rises again inside 0–1 s); excluding both sides makes it flat, as the
  re-matched alt window does (ME −0.010, NE +0.002; ME and NE flat through the window in the bottom row of the figure).
  The check's numbers (its section 5) agree for ME and NE; its counts differ by a few controls (12,169 / 9,097 / 5,800;
  its starting set was 18,304 controls, not 18,312), and its DA differences are pooled differently.
  Exact matching on the last trial's type makes the dip larger (ME −0.17, NE −0.14).
- **Which conclusions hold under all variants:** (a) NE responds to every between-trial movement type, minus the control
  +0.39 to +0.70 z, 9/9 mice, p 0.004 in every variant. (b) DA at ME onsets without licking minus the control is
  positive in every variant (+0.028 to +0.056, 12–13/15); p < 0.05 only with the −2 to +3 s window (p 0.015), 0.055–0.083
  in the other five. (c) DA at between-trial lick bouts minus the control is negative in every variant (−0.055 to
  −0.085); p < 0.05 in four variants, not with the −2 to +3 s window (p 0.055, 5/15) nor with exact outcome type +
  own-matched controls (p 0.064, 5/15), the cleanest DA comparison. Neither (b) nor (c) changes sign; both are under
  0.1 z and their significance depends on the variant, so neither is stated as a finding.

*Else:* with the wide window the controls are a quieter, sparser subset (2,002 targets unmatched, controls 0.65 SD above
the floor against 0.79), so the two windows compare different kinds of stillness; own-matched lick-bout controls cover
only 63–71 % of the bouts.

## 3b. Four kinds of movement (supporting; primary until 2026-12-14) — `fig_movement_types.png`

![movement types](figures/stage1/fig_movement_types.png)

Each response is the mean 0–1 s after movement onset minus a baseline mean over −1 to −0.2 s. For licking after the
cue (instructed bouts) the baseline is −1 to −0.2 s before that trial's go cue; for the other two kinds it is before the
movement. This bout baseline stops 0.2 s short of the cue or the movement, so that it holds none of the response; it is
not the pre-cue level of stages 4 to 6 (mean over −1 to 0 s before the go cue). A lick bout outside a trial is a bout
(licks < 0.7 s apart) that starts more than 2 s after a go cue. Movement without licking is an ME onset with no lick
from 0.5 s before to 1 s after it and none within ±1 s, not within 1.5 s after an outcome or after the go cue of an
ignored trial. Instructed bouts on auto-water trials (`extra_reward > 0`) are left out: 1,077 of 122,650 bouts, 601 of them on
trials with `earned_reward` true. Site rule; mean over mice (sites in `headline.csv`):

| Movement kind | DA (15 mice) | NE (9) | ME (15) |
|---|---|---|---|
| licking after the cue, rewarded | 2.12 ± 0.06 (15/15) | 1.17 ± 0.10 (9/9) | 1.56 ± 0.08 |
| licking after the cue, unrewarded | 0.44 ± 0.06 (14/15) | 0.84 ± 0.11 (9/9) | 0.87 ± 0.13 |
| lick bout outside a trial | −0.02 ± 0.03 (7/15, p = 0.93) | 0.44 ± 0.05 (9/9, p = 0.004) | 0.51 ± 0.04 |
| movement without licking | 0.09 ± 0.02 (14/15, p = 0.001) | 0.39 ± 0.09 (9/9, p = 0.004) | 0.46 ± 0.07 |

Raw observation: NE rises with every kind of movement, also without a cue, a reward or a lick, by about 0.4 z for a
movement of about 0.5 SD of ME. DA rises with licking after a cue, hardly with movement without licking (0.09 z), and
not with a lick bout outside a trial. Before "movement without licking" NE is already above baseline (0.3 z at −2 s).

Description: NE follows movement in general; DA follows task licking, and especially reward.

What else could explain it: the four kinds differ in how much the mouse moves (ME row), so "NE per unit movement" is
not compared here; movement without licking is preceded by other movement (pre-onset ME ~1.5 SD), which raises the
−1 to −0.2 s baseline and lowers the response. The baseline before the go cue still holds pre-cue drift (arousal before
the cue), so it is an approximation too.

**Instructed bouts, old vs new default (2026-12-12).** Before this date the instructed bouts were baselined −1 to
−0.2 s before the bout and auto-water bouts were kept. That baseline holds the go cue whenever the bout starts 0.2–1 s
after it (44,344 of 122,650 bouts, 36%; 37.8% of kept trials), so it already contained the start of the cue response.
`LEGACY` keeps the old choices (`instructed_baseline="bout"`, `instructed_drop_auto_water=False`). Mean ± SEM over
mice (mice positive, Wilcoxon p):

| Response | Old default (bout baseline, auto water kept) | New default (go-cue baseline, auto water out) | Change |
|---|---|---|---|
| DA, rewarded | 2.09 ± 0.07 (15/15, p = 6e-5) | 2.12 ± 0.06 (15/15, p = 6e-5) | +0.02 |
| DA, unrewarded | 0.41 ± 0.07 (14/15, p = 2e-4) | 0.44 ± 0.06 (14/15, p = 2e-4) | +0.03 |
| NE, rewarded | 1.11 ± 0.09 (9/9, p = 0.004) | 1.17 ± 0.10 (9/9, p = 0.004) | +0.06 |
| NE, unrewarded | 0.77 ± 0.10 (9/9, p = 0.004) | 0.84 ± 0.11 (9/9, p = 0.004) | +0.07 |
| ME, rewarded | 1.49 ± 0.08 (15/15, p = 6e-5) | 1.56 ± 0.08 (15/15, p = 6e-5) | +0.07 |
| ME, unrewarded | 0.81 ± 0.11 (15/15, p = 6e-5) | 0.87 ± 0.13 (15/15, p = 6e-5) | +0.06 |
| DA, rewarded − unrewarded | 1.68 ± 0.05 (15/15, p = 6e-5) | 1.68 ± 0.05 (15/15, p = 6e-5) | −0.00 |
| NE, rewarded − unrewarded | 0.34 ± 0.04 (9/9, p = 0.004) | 0.33 ± 0.04 (9/9, p = 0.004) | −0.01 |
| ME, rewarded − unrewarded | 0.69 ± 0.06 (15/15, p = 6e-5) | 0.69 ± 0.06 (15/15, p = 6e-5) | +0.00 |
| DA, uninstructed − instructed unrewarded | −0.44 (0/15, p = 6e-5) | −0.46 (0/15, p = 6e-5) | −0.03 |
| NE, uninstructed − instructed unrewarded | −0.33 (2/9, p = 0.02) | −0.40 (2/9, p = 0.02) | −0.07 |
| ME, uninstructed − instructed unrewarded | −0.30 (6/15, p = 0.03) | −0.36 (5/15, p = 0.02) | −0.06 |

Events: instructed rewarded 56,480 → 55,879, unrewarded 66,170 → 65,694 (258 sessions each). The go-cue baseline
raises each instructed response by 0.06–0.07; dropping auto-water bouts lowers DA by up to 0.04 (the independent
check, `docs/dane_reorg/check_stage1.md` §7, sized both). No sign changes and no p crosses 0.05. One mouse count
changes: ME, uninstructed − instructed unrewarded, 6/15 → 5/15 positive. The outcome
contrast is unchanged because both outcomes move by the same amount. The other two kinds do not change.

What else could explain the change: the two edits act on different bouts (36% hold the cue in the old baseline; 0.9%
are auto water), so the net change mixes a baseline shift with a small change in which bouts count.

ME onsets (supporting, `fig_me_onsets.png`; the rule is under "Terms used below"): 3.7 ± 0.5 onsets per minute
(15 mice). Around every ME onset NE peaks at ~1.25 z and DA at ~0.4 z.

## 4. ME by outcome (primary) — `fig_me_outcome.png`

![ME by outcome](figures/stage1/fig_me_outcome.png)

Responded trials without auto water, 100 Hz. ME 0.5–2 s after the choice, rewarded − unrewarded: **+1.05 ± 0.06 SD,
15/15 mice, p = 6e-5** (54,550 rewarded and 61,535 unrewarded trials, 258 sessions). Before the choice the two traces
are the same. Raw observation: after a reward the mouse keeps moving (licking the spout), most for about 3 s and
above the level after no reward for at least 10 s (stage 6 T5: licking +0.24 licks/s and ME +0.18 SD at 5–10 s,
14/15; the traces here stop at 3 s).

What else could explain it: the camera sees licking, so this is mostly consumption licking; it is a movement
difference that any outcome-locked FIP difference has to be checked against.

## 5. Movement before the outcome and Q_chosen (primary) — `fig_me_value.png`

![ME and value](figures/stage1/fig_me_value.png)

Per session, Pearson r of each pre-outcome measure with Q_chosen (the value of the chosen side in the fitted
behavioural model) over responded trials; the "permuted sessions" null pairs each session's Q_chosen with other
sessions' ME. Bottom camera, 15 mice, 251 sessions:

| Measure | r | r − null | mice > 0 |
|---|---|---|---|
| ME −2…−1 s before the go cue | +0.12 ± 0.02 (p = 6e-5) | +0.12 | 15/15 |
| ME −1…0 s | +0.10 ± 0.02 (p = 3e-4) | +0.10 | 14/15 |
| ME −0.5…0 s before the first lick | −0.08 ± 0.02 (p = 0.001) | −0.07 | 1/15 |
| log RT | −0.24 ± 0.03 (p = 6e-5) | −0.23 | 0/15 |

Raw observation: when the chosen side's value is high, the mouse moves more before the cue, moves less just before it
licks, and licks sooner.

What else could explain it: value and engagement drift together within a session (both fall late in a session); the
permuted-session null removes shared trends across sessions but not within one. Supporting: cross-validated
prediction (`fig_me_value_cv.png`): R² is below zero for each ME window alone (−0.05 to −0.06) and about 0 for log RT;
above the permuted-session null by +0.02 (single window) to +0.11 (ME windows + RT), 14–15/15 mice. So the link is
consistent but small.

## 6. Sensitivity: the side camera instead of the bottom camera — `fig_side_camera.png`

![side camera](figures/stage1/fig_side_camera.png)

Same analyses, side camera (14 mice, 231 sessions): ME rewarded − unrewarded +0.80 ± 0.08 (14/14, p = 1e-4); r with
Q_chosen +0.12 (−2…−1 s), +0.08 (−1…0 s), −0.07 (before the lick), −0.24 (log RT). Every sign and every p < 0.01 agrees
with the bottom camera. The side camera's outcome difference is about 25% smaller.

## 7. Supporting: the lick-triggered clock check — `fig_clock.png`

![clock](figures/stage1/fig_clock.png)

ME around each lick peaks at −0.02 s (median; bottom 258 sessions, 1,054,541 licks; side 231 sessions). No bottom
session is off by more than 0.15 s; two side-camera sessions are (816212_2025-12-23 and 12-24, both −0.21 s;
the 12-23 bottom camera is excluded by the video screen). So ME and licks share a clock to within a frame or two.

## 8. Supporting: the first 0.5 s after the go cue (M-16) — `supp/fig_cue_zoom.png`, `fig_cue_timing.png`, `fig_cue_step_rho.png`, `fig_cue_step_groups.png`, `fig_cue_native_vs_grid.png`

![filter timing](figures/stage1/fig_filter_timing.png)

**Timing limits, stated once (`supp/fig_filter_timing.png`, simulated).** The photometry is sampled at 20 Hz and
filtered at 3 Hz forwards and backwards (2nd-order Butterworth, `filtfilt`). For a step that filter moves the 10% point
75 ms earlier; for rises and transients like an indicator's, 31–75 ms earlier. It moves the 50% point by −15 to
+12 ms. It moves the peak of a transient 21–42 ms later. A brief event (shorter than one sample) is spread both ways:
the filtered trace reaches 50% of its peak 76 ms before the event, 10% at 140 ms before it and 1% at 170 ms
(`docs/dane_reorg/filter_spread.py`). So a value up to about 140 ms before an event already holds a visible part of
the response to it; stages 4 to 6 cite this number. So: **onsets cannot be read; half-rise times hold to within
15 ms; peaks come about 30 ms late; a brief event reaches 10% of its peak about 140 ms early; and the samples are
50 ms apart.** (The go cue falls at a random phase of the 20 Hz clock: first sample after
the cue at 12 / 25 / 38 ms, quartiles; so averages over trials resolve finer than 50 ms.)

![cue zoom](figures/stage1/fig_cue_zoom.png)

Raw observation, per trial, bottom camera at 500 Hz: ME steps up 10–40 ms after the cue on most trials (kept: ratio
post/pre median 2.3, > 1.5 on 72%; no response: 2.0, 64%). The ME onset (median 20 ms) is found on 80% of kept trials.
This onset is a per-trial latency at 500 Hz (ME 5 times the session's pre-cue noise above its median), not the
`ME_ONSET_KW` rule of the other sections.
The step is smaller when the mouse was already moving (within-session Spearman of pre-cue ME with the step −0.48).

- NE: responded and no-response trials share the same rise to ~0.12 s, then split (kept peak ~1.35 z at 0.35 s; no
  response ~0.9 z at 0.17 s in the mouse-mean trace; the median over mice of each mouse's own peak is 1.02 z). Fast and slow RT give the same NE trace (half-max difference −10 ms, p = 0.06, 9 mice).
- DA: smaller from the start without a response (1.07 vs ~1.9 z, 0–0.3 s); the same in every ME-step tercile.
- Half-max of the mouse-mean trace (median over mice), kept: ME 16 ms, whisker pad 22 ms, NE 65 ms, DA 85 ms.
  This is the cue-evoked order (NE's half-max 20 ms before DA's, within the filter's −15 to +12 ms on each).
  Around large transients NE comes 0.09 s after DA (stage 2, section 6), and after the choice NE's peak is
  later than DA's (0.45 vs 0.40 s, stage 5, section 6a). Different events, different orders; none supports a
  claim about which signal leads.
- Trial by trial (0–0.3 s, Spearman within session, mean over 9 mice): NE vs the step +0.11 (p = 0.04), vs pre-cue ME
  −0.12 (p = 0.04), vs post-cue ME +0.02 (p = 0.50); among trials that were still before the cue, +0.04 (p = 0.10).
  NE's pre-cue baseline follows pre-cue ME (+0.39 kept, +0.41 no response, p = 0.004). DA vs the step +0.03 (p = 0.33).
- NE without a visible step (ratio <= 1.1): kept 0.64 z (6,129 trials, p = 0.004), no response 0.29 z (679 trials,
  p = 0.02), against ~1.0 z with a step.

Description: the cue moves the mouse within ~15 ms and raises NE and DA; the trial-to-trial NE–step link is consistent with
movement before the cue, not the size of the evoked movement, carrying it: the step and pre-cue ME are
anti-correlated (rho −0.48), so the two cannot be separated cleanly, and among trials still before the cue the step
link is +0.04 (p = 0.10, 9 mice), which is weak evidence and not absence. No difference in NE timing was detected
between early- and late-onset terciles of ME (half-max difference 0 ms, p = 0.63, 9 mice, 50 ms samples).

What else could explain it: a cue response and a startle response are almost the same event here, so the latency
split has little leverage; whole-frame "no step" can hide a small movement; the NE–baseline coupling can run either way
(arousal causing movement).

## 9. Supporting: our trace code against Rachel's functions — `supp/fig_rachel_check.png`

![rachel check](figures/stage1/fig_rachel_check.png)

On the 3-channel asset (the one `fip_15` ran on; pair rule, 36 sessions, 3 mice), the outcome-aligned `data_z_norm`
traces from our vectorised event-triggered response equal Rachel's
`aind_dynamic_foraging_data_utils.alignment.event_triggered_response(..., censor=True)` on every trial and lag:
72 session x signal, 15,764 responded trials per signal (extra-water trials included), 2,549,696 values, largest
difference 0.0, NaN in the same places. The by-outcome mouse traces
from these are in the figure; those leave out the 140 extra-water trials (15,624 trials).

## Equivalence with the old modules

`docs/dane_reorg/equiv_signals_overview.py` (run from `code/dane`) runs each old computation and the new entry point
with `LEGACY` on the same sessions and compares every numeric column of every table (rows matched on their keys; rows
and NaN placement must match; pass at 1e-10). Result: `docs/dane_reorg/equiv_signals_overview.csv`, 100 rows
(table x column), 99 pass. Rerun 2026-12-12 after the instructed-bout change, with the `LEGACY` runs recomputed: same
100 rows, same 99 pass, CSV byte-identical.

| Old code | Tables compared | Largest difference |
|---|---|---|
| `analysis/me_task.py` (M-1) | inventory, clock per session and its traces, go-cue and choice traces by outcome per session (685,578 and 489,978 values), outcome window (both rules), Q trial table, r and CV R² per session, numbers | 0.0 |
| `analysis/movement_responses.py` (M-2), pair rule | numbers, session and animal values, animal traces, summary | 0.0 |
| `analysis/movement_responses.py` (M-2), site rule | numbers, session / site / animal values, site and animal traces, summary | 0.0 |
| `analysis/task_responses.py` (fip_15 port), table path | traces by outcome and by RPE group, trial counts per session x site x group, sessions out of the RPE groups | 0.0 |
| `analysis/task_responses.py`, notebook path (3-channel asset) | traces by outcome; our ETR against Rachel's on every trial and lag | 0.0 |
| `docs/dane_ports/m16_cue_startle_*.py` (M-16) | trial scalars (125,439 trials), animal traces (853,979 values), latencies, step and pre-cue rho, step groups | 2.2e-16 |

Two notes:

- **Not 0.0, below tolerance:** M-16 rho and step-group means differ by up to 2.2e-16 (summation order in pandas
  group means).
- **The one row that fails:** the old M-16 run wrote its latency table to CSV, and the peak heights there are float32
  values printed to 7 digits (largest difference 2.1e-7, at DA, fast RT, peak 4.199806). The same numbers are equal as
  float32, and the old `main()`'s loop run in memory on the old traces matches the new table exactly (row "latencies
  (old main()'s loop in memory)", 0.0). Not a computational difference; tolerance left at 1e-10.

The new entry point re-extracts the M-16 snippets from the assets; the old one read its cache
(`scratch/dane/m16/cache`, 258 sessions). They agree exactly, so the cache is current.

## Old default vs new default

Headline numbers that change between the old defaults (`LEGACY`) and the agreed new defaults (the `headline`
tables; full list in `docs/dane_reorg/equiv_signals_overview_defaults.csv`, rows with `comparison` = "LEGACY vs
default"; its 24 rows with "default 2026-12-11 vs default 2026-12-12" are the instructed-bout rows of section 3b). The ME-only sections (M-1) and the ME task
traces have no default change and are identical. Mean over mice (p, mice):

| Number | Old default | New default | Why it changes |
|---|---|---|---|
| DA go cue, rewarded, 0–2 s | 1.41 (p = 6e-5, 15) | 1.26 (6e-5, 15) | display unsubtracted (old: minus `baseline_precue`) |
| DA go cue, unrewarded, 0–2 s | 0.25 (p = 3e-4, 15) | 0.03 (0.45, 15) | same |
| DA outcome, rewarded − unrewarded | 1.21 (15) | 1.28 (15) | same |
| NE go cue, rewarded, 0–2 s | 0.88 (p = 0.002, 10) | 0.72 (0.004, 9) | baseline; and the site rule now counts only sessions with ME (815334 out) |
| NE go cue, unrewarded, 0–2 s | 0.54 (10) | 0.34 (9) | same |
| NE outcome, rewarded − unrewarded | 0.40 (10) | 0.44 (9) | same |
| ME onsets per minute | 4.57 (p = 0.002, 10) | 3.70 (1e-4, 15) | pair rule (10 mice) -> site rule (15); 40 ms lick refractory |
| DA, licking after the cue, rewarded | 2.01 (10) | 2.12 (15) | same; and since 2026-12-12 the go-cue baseline and auto water out (section 3b) |
| DA, licking after the cue, unrewarded | 0.32 (p = 0.02, 10) | 0.44 (2e-4, 15) | same |
| DA, movement without licking | 0.069 (p = 0.04, 10) | 0.092 (9e-4, 15) | same |
| DA, lick bout outside a trial | −0.05 (0.28, 10) | −0.02 (0.93, 15) | same |
| NE, movement without licking | 0.37 (p = 0.004, 10) | 0.39 (0.004, 9) | same |
| NE, lick bout outside a trial | 0.48 (10) | 0.44 (9) | same |
| ME, licking after the cue, unrewarded | 0.97 (10) | 0.87 (15) | same |

No sign changes. One number crosses p = 0.05: DA at the go cue on unrewarded trials (0.25, p = 3e-4 -> 0.03,
p = 0.45). That is the baseline convention: with the pre-cue level subtracted, the shared cue response shows as a
positive mean; unsubtracted, DA's pre-cue level is below zero (about −0.15 z) and the cue peak and the later dip
cancel over 0–2 s.

## Step reports this draws on

- `docs/dane_ports/m1_me_task.md` (M-1: ME by outcome, Q_chosen, clock check)
- `docs/dane_ports/m2_movement_responses.md` (M-2: four movement kinds, ME onsets)
- `docs/dane_ports/m7_fip15_port.md` (fip_15 port: task traces, RPE groups, the check against Rachel's functions)
- `docs/dane_ports/m16_cue_startle_raw.md` (M-16: cue zoom, filter timing)
- `docs/dane_consolidation.md` (stage plan, agreed defaults); `code/dane/README.md` (entry-point rules)

## Choices I made

- **One file for primary + sensitivity, one for supporting.** The main file is ~1,800 lines; the supporting sections
  (~1,150) went into `signals_overview_supp.py`, as the rule allows. Alternative: one file over 2,500 lines. Matters
  for reading only.
- **Task traces on the site rule, not the pair rule.** The README's agreed default for one signal. Alternative: the pair
  rule (fip_15's notebook path); the Rachel check keeps that, on the 3-channel asset.
- **ME on the same axes in the task traces** is the 20 Hz grid ME of the same sessions (ME is a "site", one per mouse).
  Alternative: the 100 Hz ME of section 4; same shape, finer.
- **Summary window 0–2 s after the event, rewarded − unrewarded per mouse** for the task-trace headline. Not in the
  old code (fip_15 used several windows on the pair trials). Alternative: 0.33–1 s (Rachel's); signs would not change,
  sizes would.
- **Movement kinds and ME onsets use the site rule** (agreed default) with `site_need_me=True`; ME onsets are counted
  once per session (the ME "site"). Old default: pair rule. Changes numbers (table above), not signs.
- **The 40 ms lick refractory** applies to every lick of the FIP sections (bouts, movement without licking). Licks of
  the M-1 ME-only sections are not filtered (M-1 never filtered them; the clock check uses every lick). Alternative:
  filter those too; it removes ~2% of licks and is unlikely to move the clock lag.
- **Example session 818586_2026-01-20, 900–960 s**: a session with all three signals and good ME; only two of the
  eight trials in the window are rewarded. Alternative: a window with more rewards.
- **The filter-timing simulation is new code**: a step, exponential rises (tau 20, 50, 100 ms) and three transients
  (rise/decay 30/150, 50/300, 100/500 ms) through a 2nd-order 3 Hz Butterworth, `filtfilt`, at 1 kHz. Other shapes move
  the numbers by tens of ms (peaks 8–61 ms late over a wider rise/decay grid I tried), not the conclusion.
- **The brief-event numbers (2026-12-12)** come from a 1 ms impulse through the same filter
  (`docs/dane_reorg/filter_spread.py`). An event shorter than a sample gives the widest backwards spread this filter
  can give (10% at 140 ms); for the indicator-shaped transients above it is 41–75 ms. Stages 4 to 6 quote the
  140 ms as the bound. Alternative: quote the transient range; it would make the later "values just before the
  cue or outcome" caveats look smaller than the worst case.
- **Rachel check, traces only**, as asked; fip_15's window means, peak latencies and coupling are not ported here.
- **medNAcc** (2 sites, 2 mice) stays in the tables and the headline (marked "medNAcc"), not in the figures or the text.
- **Colours** are `shared/style.py`'s (DA blue, NE vermillion), the reverse of the kinematics repo's FIP notebooks
  (DA vermillion, NE blue). I kept the shared style so every figure of this entry point agrees.
- **Two M-2 points fixed on 2026-12-12, legacy kept** (section 3b, old vs new table):
  - The baseline of an instructed lick bout was −1 to −0.2 s from the bout, which holds the go cue when the bout starts
    0.2–1 s after it (36% of bouts, 37.8% of kept trials). New default `instructed_baseline="go_cue"`: −1 to −0.2 s
    before that trial's go cue. Alternative: a baseline before the bout that stops before the cue (variable length).
    Matters little: +0.06 to +0.07 on each instructed response, the outcome contrast unchanged.
  - Auto-water bouts (`extra_reward > 0`; 1,077 of 122,650; 601 counted rewarded, 476 unrewarded) were in the split.
    New default `instructed_drop_auto_water=True`. Only the auto-water trial itself is dropped, not the trial after
    it (the S-4 `kept` flag drops both). Alternative: use `kept`; that removes about 1,000 more bouts and is unlikely to
    move a mean by more than a few hundredths.
  - `LEGACY` sets `instructed_baseline="bout"` and `instructed_drop_auto_water=False`, so the equivalence still runs
    the old choices.
- **Figure colours (2026-12-12):** ME is dark grey everywhere (`SIG_COLOR["ME"]`; `shared/style.py` has no ME
  colour), the two cameras are dark grey (bottom) and mid grey (side, drawn as an outline in the clock histogram), and
  log RT is mid grey. Legends in the cue figures sit above or below the traces.
- **The supporting file's settings class is `Settings`** like the main file's; `SuppSettings` stays as an alias.
- **Old-code points I did not change** (reported, reproduced as they were):
  - fip_15 port: the per-trial peak rule uses the raw value where its text says baseline-subtracted (not used here).
  - M-1: the two side-camera clock outliers (816212_2025-12-23 and 12-24, −0.21 s) stay in; the bottom camera of
    12-23 is already excluded by the video screen.
  - M-16: its numbers came from a cache; re-extracting gives identical tables, so it is current with S-4 v2.
  - `group_traces` exists in both files (the supporting file has a by-outcome copy) because an analysis file may not
    import another. A candidate for `shared/` if a third entry point needs it.
- **No-movement controls (section 3c).** Exclusion window −1 to +1 s (the measured span); alternative: the displayed
  span −2 to +3 s or longer, which would leave fewer, stiller candidates and probably shrink the control's negative ME
  and NE "response" (matters for NE's size, likely not its sign). Candidate grid 0.1 s (finer changes nothing material).
  Greedy nearest-neighbour matching, caliper 0.2 SD, seed 0 per session (crc32 of the session id), controls ≥ 2 s
  apart; alternative: optimal matching or matching with replacement; with distances of median 0.016 SD it likely does
  not matter. Matched on log time since the last outcome and time in session only, not on the last outcome's type;
  this could matter for DA. Candidates must be > 2 s after the go cue; the ME onsets without licking they are matched
  to are not held to that rule (section 3b's definition, unchanged). Differences are session-paired (event − control
  in sessions with both), then site -> mouse; alternative: mouse means subtracted; same sessions in almost all cases.
- **No-movement sensitivity (section 3c, `nomove_sensitivity`).** Five variants chosen by the orchestrating session's
  review (wider window, exact last outcome type, own-matched controls, both, targets > 2 s after a cue); the default is
  kept. "Last outcome type" is the last *finished* trial (ignored trials finish at their go cue); alternative: the last
  responded outcome only. Own-matched controls use a separate seed per event type ((seed, crc32, k)). In the
  targets > 2 s variant the other ITI types are compared with the controls matched to the reduced target set. Likely
  matters only for the significance of DA (b) and (c), which is marginal anyway.
- **Both exclusion windows stored (section 3c, 2026-12-16).** Default −1 to +1 s (Matt's specification), alt −2 to +3 s
  (`nomove_win_alt`) computed beside it with the same tables (pairs, match quality, unmatched targets, ME check,
  balance, DA cells). Recommended switch to −2 to +3 s is Matt's decision; DA statements are written to hold under
  both. Balance and ME-check choices: pre-event level −2 to −1 s; "high ME" = a 20 Hz sample in −1 to +1 s above the
  session mean + 2.5 SD (an approximation of the onset rule, as in the check); terciles of time since the outcome over
  each window's controls; DA cells without a minimum number of controls per session (the main panels use 3). Post hoc
  subsets keep the main rule of ≥ 3 controls per session for the means (the counts are all controls in the subset).
