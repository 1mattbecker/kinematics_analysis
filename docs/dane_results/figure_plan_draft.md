# Figure plan for the DA/NE movement paper (draft)

_2026-12-14. Draft for Matt's review; not committed. Branch `remote/dane-figure-plan`, from
`remote/dane-wip-tail-rpe-figs` (`18c9514`). Read-only pass: no analysis was run and no code changed. Every
number below is quoted from a stage document, the deck manifest or the two working decks, with the source
named. Where I did arithmetic on quoted numbers it is marked "my arithmetic"._

**Decisions so far (Matt, 2026-12-14).**
- DA–NE covariance and trial-by-trial coupling stay supplementary (S7).
- Fig 7's reading (DA's unrewarded slope is not claimed as RPE coding) is accepted provisionally, until the
  panels have been looked at.
- The weak movement control (Fig 5d) and the missing isosbestic checks are carried as marked to-dos on the
  panels they affect, not as blockers.
- n is maximised for each question; no single site rule across the paper (section 3).

Sources and how they are cited:

- `S1`–`S6`: `docs/dane_results/stage1_…md` to `stage6_…md`, with the section number.
- `deck NN`: `docs/dane_results/figures/deck_2026-12/slideNN_…` and its `MANIFEST.md` row.
- `tail deck NN`, `RPE mock N`: slides of the two working decks listed in
  `code/dane/fig/wip_2026_12_14/README.md`; `tN`, `hN`, `mN` are the figure functions in that folder.
- "new": no stored figure or table gives this panel yet.

---

## 1. The argument in five sentences

1. NE (LC axons in PL) rises with every movement, with or without a task event; DA (lateral NAc) rises at the
   cue and the outcome and shows no net response to movement between trials.
2. Over the whole session NE follows motion energy at every timescale; DA's correlation with movement and with
   NE is confined to lick bouts.
3. A movement → signal relation learned between trials predicts NE in the task period and leaves DA 0.3–0.5 z
   above its prediction.
4. Pre-cue DA rises with expected value; a sum of decaying responses to recent rewards, in seconds, accounts
   for most of that, whole-body movement for little, and licking cannot be separated from its first 15 s.
5. After the outcome NE is graded by RPE within an outcome and the grading survives three movement controls
   on rewarded trials; DA's within-outcome grading changes sign with the baseline, because the baseline
   carries the tail of sentence 4.

Seven main figures follow from this: three for section 1, two for section 2, two for section 3.

## 2. Where I would change the proposed structure

The three sections and their order hold. Section 2 before section 3 is the right order: the DA part of
section 3 cannot be read without the tail. Five changes:

1. **Section 1 needs the encoding model and the between-trial kernel as its third figure**, beyond PETHs and
   correlation. The PETHs depend on which events are picked and the correlations cannot separate task from
   movement; the kernel is the only test in which movement is learned where there is no task. Section 3 then
   reuses the same kernel as a movement control, so it has to be introduced first.
2. **Section 2's finding is the tail; movement is its control.** The data answer "how much is movement?" with
   "little for whole-body ME, undecidable for licking in the first 15 s" (tail deck 19–21). The figure title
   should state what sets pre-cue DA, and the movement result should be one panel with its limits.
3. **Section 2 should not conclude "the tail, so not value".** Reward rate is a form of value, which is the
   problem. Q is a recency-weighted average of past rewards counted in trials; the tail is a recency-weighted
   sum of past rewards counted in seconds. Both are reward history. The analysis shows which form pre-cue DA
   follows (real time, summed over rewards, blind to the chosen side as modelled), and it cannot say whether
   that is a passive leftover of earlier reward responses or a reward-rate signal the animal uses. S6 §5
   says the same: the test separates the clock, and the tail and RPE overlap (R² 0.48 for DA). The claim the
   figures can back is "pre-cue DA follows reward recency in seconds, summed; a trial-indexed Q adds 0.7 % of
   variance to it" (tail deck 17).
4. **Section 3 is two figures with two different points.** NE: graded by RPE, movement removes a third on
   rewarded trials. DA: the answer depends on the baseline. The DA figure is a consequence of section 2 and
   has no movement question in it (S4 §4: the kernel leaves DA nearly as it was).
5. **DA–NE co-variation is absent from the structure.** A reader of a dual-recording paper will ask for it.
   I keep the whole-session DA–NE r and its loss outside lick bouts in Fig 2, and put the covariance split
   (S3 §3–4) and the trial-by-trial coupling (S5) into one supplementary figure. If you want "DA and NE share
   little beyond task and movement" as a main claim, that supplementary figure has to become main.

## 3. Rules applied to every main figure

- **Traces are drawn as recorded** (no baseline subtracted), with the pre-cue window shaded. A reader then sees
  the baseline before any number depends on it.
- **Mouse is the unit** in every summary panel: one dot per mouse, mean bar, mice positive and Wilcoxon p.
  Bars without dots (deck 21) hide whether 9 mice agree.
- **One trial rule** for every per-trial panel: S-4 `kept` trials (responded, no auto water, not the trial
  after auto water).
- **n is maximised for each question** (decided 2026-12-14). A panel is restricted only by what it needs:
  usable ME, the same-side DA–NE pair, or behaviour-model latents. Each panel states its mice and sessions.
  Where a figure contrasts DA with NE ("DA has a tail, NE has none"), the DA panel marks the mice that also
  have NE, so the contrast can be read within the same animals without a second analysis.
- **One or two example mice for the whole paper.** The deck and WIP figures use five different example
  sessions (section 8, item 13).

---

## 4. Section 1: DA and NE against movement

### Fig 1. NE rises with every movement; DA rises with the cue and the outcome

| Panel | Shows, and the point | Source | n | Baseline |
|---|---|---|---|---|
| a | One minute of one session: DA, NE, ME, licks, go cues, outcomes. NE fluctuates by ~2 z between trials with movement; DA moves at cues and outcomes | deck 06 (`signals_overview.plot_example`), S1 §1 | 1 session (818586_2026-01-20, 900–960 s) | as recorded |
| b | Task trials aligned to the go cue: rewarded, unrewarded, no response; DA, NE, ME. The cue alone raises all three; the outcome then splits DA most | deck 08 top row (`plot_movement_contexts`), S1 §3 | 258 sessions; DA 15 mice, NE 9 (106 sessions), ME 15; 54,405 / 61,360 / 8,051 events (no response: 202 sessions) | as recorded |
| c | Between-trial events aligned to onset: lick bout, ME onset with licking, ME onset without licking. NE rises at all three; DA shows a brief rise and dip at lick bouts and little else | deck 08 bottom row, S1 §3 | 112,943 / 9,027 / 18,417 events (258 / 255 / 251 sessions) | as recorded |
| d | Response per mouse for the six event kinds. NE +0.39 to +0.56 z at every between-trial event (9/9); DA −0.02 (7/15, p 0.93), −0.05 (6/15, p 0.42), +0.09 (14/15, p 0.001); cue alone DA +0.51, NE +0.51 | deck 09, S1 §3 table | as b and c | **change**: mean 0–1 s minus mean −1 to −0.2 s |

Why `change` in panel d: the question is whether an event evokes a response, and the level before the event
differs between event kinds (NE is already +0.3 z two seconds before movement without licking, S1 §3b). The
as-recorded traces sit directly above it.

What else could explain it: a fibre motion artefact that follows body movement would look the same as "NE
rises with movement" (no isosbestic channel analysed, S1 answer); the DA baseline before between-trial events
is still falling after the last reward (42–48 % of these events come within 10 s of a reward, S1 §3), which
pushes DA's `change` response down.

Wording the figure cannot back: deck 09's caption says DA does "not" respond to ITI movement. The trace has
two phases at a lick bout (+0.2 z at onset, −0.25 z at 0.5 s) that the window averages to zero, and +0.09 z
(14/15) at movement without licking. "No net response over 0–1 s" is what panel d shows.

### Fig 2. Over the session NE follows movement; DA's correlations are confined to lick bouts

| Panel | Shows, and the point | Source | n | Baseline |
|---|---|---|---|---|
| a | 90 s of one session: DA, NE, ME, lick rate, lick bouts shaded. The mask "inside / outside lick bouts" shown on the data | deck 11 (`signal_relations.fig_correlation`, example panel), S2 §1 | 1 session (800886_2025-09-03) | none (z-scored traces) |
| b | Cross-correlation, mean ± SEM over mice: DA–NE, DA–ME, NE–ME. All peak within ~0.1 s of zero; NE–ME is the largest | deck 12 (top, second panel), S2 §2 and §5 | DA–NE 127 sessions, 10 mice (pair rule); DA–ME 392 fits, 15 mice; NE–ME 111 fits, 9 mice (site rule) | none |
| c | Coherence, mean ± SEM over mice, with the shift null. NE–ME 0.63 above null at 0.02–0.1 Hz and 0.56 at 0.1–0.5 Hz; DA–NE 0.11 and 0.12 | deck 12 (top right), S2 §2 | as b | none |
| d | Zero-lag r per mouse, whole session and outside lick bouts, paired. DA–NE 0.21 → 0.03 (7/10, p 0.28); DA–ME 0.30 → 0.03 (12/15, p 0.11); NE–ME 0.53 → 0.46 (9/9) | deck 12 (bottom left and right, to be drawn as one paired panel), S2 §3 | as b | none |

What else could explain it: DA varies less outside lick bouts, which lowers r with the same coupling; inside
bouts DA and NE could both respond to reward and not to each other (S2 answer).

### Fig 3. A movement relation learned between trials predicts NE in the task and leaves DA above it

| Panel | Shows, and the point | Source | n | Baseline |
|---|---|---|---|---|
| a | 30 s of NE with the full model's prediction and its three parts (task events, licks, ME). Between trials the model follows NE only through ME | deck 14 (`encoding_model.plot_example`), S3 §1 | 1 session (818586_2026-01-29, PL) | none |
| b | Cross-validated R², alone and unique, per mouse. NE: ME alone 0.40, ME unique 0.24, events and licks unique < 0.01. DA: events alone 0.40, unique 0.11; licks 0.044; ME 0.015 | deck 15 (`plot_variance`), S3 §2 | NE 9 mice, 111 fits; DA 15 mice, 392 fits; 258 sessions | none |
| c | The between-trial kernel: which time it is fitted on, and the fitted ME and lick-rate kernels for NE and DA | `docs/dane_results/figures/stage3/between_trial_kernel.png`, S3 §5; the fit-set diagram is new | 557 site × session fits, 258 sessions; NE 9 mice, DA 15 | none |
| d | Go-cue-aligned NE and DA, observed and predicted by that kernel, mouse mean. NE's trace is reproduced; DA's cue and outcome responses are not | new as a panel; the computation exists in `wip_2026_12_14/rpe_psth.py` (`kernel_cue`) | as c | as recorded |
| e | Observed minus predicted, per mouse, task and outcome periods, default and clean fit sets. NE +0.04 / +0.07 (n.s.), clean +0.05 / +0.08; DA +0.32 / +0.44 (15/15), clean +0.39 / +0.52 (15/15). Beside it NE's transfer R² in the task period: default 0.38 (median 0.39, 9/9), clean 0.19 (median 0.32, 7/9) | deck 17 (`plot_kernel_fit_sets`), S3 §5 table | as c | none |

Panel e has to carry NE's transfer R² with both fit sets. An offset of zero says only that the mean level
matches; "movement predicts NE in the task" is a statement about R², and that number depends on the fit set
(S3 §5). DA's transfer R² (0.13 → 0.02) goes to the supplement; the DA claim rests on the offset alone.

What else could explain it: a common driver of both the signal and movement (arousal) is indistinguishable
from movement in any of these panels; DA's offset could be a nonlinear movement response that a linear kernel
fitted on small between-trial movements cannot extrapolate (mean ME 0.7–0.8 between trials, 1.5 in the task,
S3 §5).

### Section 1 supplement

| Fig | Content | Source | Supports |
|---|---|---|---|
| S1 | Filter timing limits; first 0.5 s after the cue at 500 Hz | S1 §8 (`fig_filter_timing`, `fig_cue_zoom`) | Why no figure makes a latency or lead claim |
| S2 | Go cue and choice alignment by outcome; when between-trial events fall relative to the last outcome and reward; lick-free ME onsets in and out of the task | deck 07; S1 §3 (`fig_context_timing`); S3 §8 (`iti_onsets`) | Fig 1c–d: DA's lack of response to lick-free movement holds inside the task too (4,005 onsets, 245 sessions) |
| S3 | Which movement: lick rate, whisker pad, side frame, bottom frame; side-camera repeats | S2 §4–5 (`effectors`, `sensitivity`), S3 §8 (`effectors`) | Fig 2: one ME trace is enough; DA–ME 0.30 is what licking passes on (DA–lick rate 0.50; DA unique lick R² 0.169, 13/13) |
| S4 | Lick-rate pairs, inside-bout column, coherence by band, peak-r sign flips, go-cue check, opposite hemisphere | S2 §3, §5, §6; deck 12 bottom middle | Fig 2d: zero-lag r is the right summary; removing cue periods does not change it |
| S5 | Kernels of the continuous model; cross-validated against in-sample; shifted-ME null; lag span and lead limit | S3 §2, §6–8 (`kernels`, `sensitivity`, `supporting`) | Fig 3b |
| S6 | Kernel fit sets (default, gap 4.5 s, less data, clean), transfer R² for NE and DA, DA's lead weights | S3 §5–6 (`kernel_r2`, `kernel_fit_sets`) | Fig 3e: the offsets hold in every fit set; transfer R² does not |
| S7 | DA–NE covariance in both entry orders, residual r by timescale, and trial-by-trial coupling within outcome under three conventions and with covariates | deck 16, S3 §3–4; deck 24–26, S5 §2–4 | The DA–NE statement of Fig 2 (see section 2, item 5) |
| S8 | Clock check; trace code against Rachel's functions | S1 §7, §9 | Methods |

### Section 1 gaps

1. **To-do, carried as a marked caveat on Fig 1–3: no figure can yet back that the NE–movement relation is
   neural.** Every stage lists the missing
   isosbestic or motion-artefact channel as a limit. For a paper whose first claim is "NE follows movement",
   this is the control a reviewer asks for first. The NWB-stage isosbestic work lives outside the stage
   outputs (`fip-controls`), so it is outside this plan's sources.
2. **DA at between-trial events is measured on a falling baseline.** Not tested: a split by time since the
   last reward, or the same response with the tail removed (S1 §3 lists both as not done). My arithmetic from
   S6's kernel (+0.43 z at 5 s, τ 6.6 s): 10 s after a single reward the tail falls by about 0.03 z per
   second, the same order as DA's three between-trial responses (−0.02, −0.05, +0.09). The contrast with NE
   (0.4–0.56 z) is safe; "zero" for DA is not.
3. **The biphasic DA response at lick bouts has no number.** Phase windows (for example 0–0.3 s and
   0.3–0.8 s) are listed as not tested in S1 §3.
4. **Fig 2d has no answer to range restriction.** A panel or a number giving each signal's SD inside and
   outside bouts, or a regression slope in place of r, would close the caveat S2 states itself.
5. **Fig 3d does not exist as a figure** (observed against kernel-predicted traces, not split by RPE).
6. **Fig 3a shows NE only.** The same function on a lateral-NAc site of the same session gives the DA
   counterpart.
7. **Fig 1a's window has two rewarded trials of eight** (S1 "Choices I made"); a window with more rewards and
   some between-trial movement shows both points of the figure.

---

## 5. Section 2: what sets pre-cue DA

### Fig 4. Pre-cue DA carries the summed tail of recent rewards, in seconds

| Panel | Shows, and the point | Source | n | Baseline |
|---|---|---|---|---|
| a | Go-cue-aligned DA and NE by Q tercile. DA is offset before the cue (−0.34, −0.23, −0.03 z from low to high Q) and the offset rides through the cue response; NE's terciles overlap (−0.20, −0.21, −0.15) | tail deck 03 (`fig_tail_deck.psth_by_q`, `t_psth_q.png`); not in S6 | DA 24 sites, 251 sessions, 15 mice; NE 10 sites, 105 sessions, 9 mice | as recorded; samples within 3 s of the previous outcome dropped |
| b | Outcome-aligned DA and NE out to 10 s, rewarded against unrewarded, each trial cut at the next go cue, with lick rate and ME below; 10–15 s only in a separate, labelled long-ITI panel (trials uncut at 15 s). The tail seen directly as a trace, next to the post-reward licking | S6 T5 (`supp_t5_post_outcome.png`, `supp_t5_post_outcome_long_iti.png`); lick rate and ME also tail deck 02 (`t0_post_outcome`) | lick and ME: 258 sessions, 15 mice, 54,025 / 61,098 trials | as recorded |
| c | Pre-cue level against time since the previous outcome, after a reward and after no reward; DA, NE, ME. DA +0.40 z at 5–6 s, +0.11 at 13–20 s (15/15); NE one bin only; ME +0.22 at 5–7 s, gone by 13 s | deck 29 (`precue_state` `fig1_raw`), S6 §1 | DA 15 mice, 192,534 site-trials; NE 10 mice, 60,776; ME 15 mice, 110,254 | pre-cue level (−1 to 0 s) |
| d | The model on one session: continuous DA, outcome ticks, the summed-kernel tail, the pre-cue levels | tail deck 05 (`t4`); deck 28 is an earlier version of the same idea | 1 session, mouse 800886 (r 0.51 between pre-cue level and tail) | pre-cue level; tail drawn with a display offset |
| e | Kernels for reward, no reward, no response; DA, NE, ME. Only rewards leave a tail and only DA's lasts: +0.43 z at 5 s, τ ≈ 6.6 s (IQR 5.4–9.2), +0.04 at 36 s; ME +0.27, τ ≈ 4.0 s; NE within ±0.05 after 7 s | deck 30 (`fig2_kernels`) / `t3`, S6 §2 | DA 15 mice (296 sessions), NE 10 (132), ME 15 (258); held-out R² 0.16 / 0.010 / 0.058 | pre-cue level |
| f | Held out: pre-cue level after runs of rewards and omissions, observed and predicted. Summed tails reproduce DA's streak curve (slope 1.01, r 0.99, median over mice); the last outcome alone does not (1.31) | tail deck 12 (`t5`), S6 §2–3 (`fig1b_streaks`, `fig3_streak_prediction`) | DA 15 mice, NE 10, ME 15 | pre-cue level, session mean removed |

What else could explain it: a slow drift of DA with reward rate over minutes acts like the tail's slow part
without being a response to single rewards (S6 §6); the 5–15 s part is DA during the licking that follows
rewards (S6 §7); a slow post-reward change in the photometry signal that is not dopamine cannot be excluded
without the isosbestic channel.

### Fig 5. The tail accounts for most of pre-cue DA's value dependence; whole-body movement for little

| Panel | Shows, and the point | Source | n | Baseline |
|---|---|---|---|---|
| a | Pre-cue level by Q bin, observed and held-out tail, and their difference; DA, NE, ME. DA and tail overlap from Q 0 to 0.7; above 0.7 DA is 0.06 z over the tail | tail deck 14 (`t6`); not in S6 | not stated on the slide; tail deck 04 gives 110,461 trials, 251 sessions, DA 15 mice, NE 9, ME 15 for the same rows | pre-cue level, session mean removed |
| b | Pre-cue DA against time since the last reward, split by Q tercile, observed (solid) and tail (dashed). At equal time since reward the terciles differ by what the tail predicts, except at 5–8 s (0.31 z observed, 0.15 predicted) | tail deck 15 (`t7`); not in S6 | cells with ≥ 20 trials and ≥ 5 mice; 15 mice | pre-cue level |
| c | DA reward kernel with outcomes only, with ME onsets as events, with licks as events. Licks halve the 5–10 s kernel (0.29 → 0.12, 15/15); ME does not (0.26); 15–50 s is unchanged by either | tail deck 19 (`t2`, stage 6 `ev_kernels_per_mouse.csv`), S6 §7 | DA, sessions with usable ME, 15 mice | pre-cue level |
| d | Value slope of pre-cue DA per mouse with no covariate, movement covariates, the held-out tail, tail + movement: 0.54 → 0.44 (14/15 lower, p 0.0002) → 0.09 → 0.07. The tail's weight with movement added: 0.89 → 0.83 | tail deck 20 (`t11`, `tail_movement_control.py`); not in S6 | 311,928 site-trials, 251 sessions, 15 mice | pre-cue level |

Panel b is the most direct panel of the section and needs no slope model: if DA followed a trial-indexed value
beyond reward recency, the solid terciles would be further apart than the dashed ones at every time since
reward. Panel d is the summary the section title promises; panel c states its limit.

What else could explain it: the movement covariates in panel d are three per-trial summaries fitted in
sample (pre-cue ME, log time since the last lick, licks since the previous choice), set against a tail with 48
free kernel values; a movement model of equal flexibility has not been tried (gap 2 below). The tail and Q
are built from the same rewards, so "accounted for by the tail" does not mean "not value" (S6 §5).

### Section 2 supplement

| Fig | Content | Source | Supports |
|---|---|---|---|
| S9 | How the tail model works on one trial: history, tent basis and kernels, summed contributions, design matrix | tail deck 06–09 (`fig_tail_howto` h1–h4) | Fig 4d–e (methods) |
| S10 | Seconds against trials (held-out R² 0.183 against 0.140, 15/15); fixed-τ sweep; pre-cue window −0.5, −1, −2 s; streak definition | S6 §3, §6 (`fig6_sensitivity`) | Fig 4e: the clock is seconds; the answer depends on the slow part |
| S11 | Calibration of the held-out tail (slope 0.98 DA, 0.85 ME, 0.70 NE); variance explained by Q, tail, both (DA 10 %, 18 %, 19 %; in sample); pre-cue slope with lags R1–R6 + elapsed time | tail deck 16–18 (`t8`, `t9`, `t10`); S6 §5 (`fig5_carryover`) | Fig 5a and d |
| S12 | Movement before the cue and value: ME −2…−1 s against Q_chosen (r +0.12, 15/15, 251 sessions) | S1 §5 (`fig_me_value`) | Why movement was a suspect for Fig 5 |
| S13 | Pre-cue DA and the next RT: r −0.126 (0/15 positive); −0.042 with the tail removed; −0.008 with response size and reward two back | deck 32 (`fig4_rt`), S6 §4 | Behavioural relevance of the pre-cue level |
| S14 | Kick scaling with the trial's DA response; fast and slow tail parts against RT; elapsed time against the impulse model | S6 §3, §7 | Fig 4e |

### Section 2 gaps

1. **Four of the ten main panels rest on results that are in no results document and no stage output**: go-cue
   traces by Q (4a), post-outcome licking and ME (4b), the Q-bin and time × Q panels (5a, 5b) and the movement
   control (5d). They exist only in `fig/wip_2026_12_14/` with module constants in place of `Settings` and no
   counts table (`REFACTOR_PLAN.md`). The section's headline number comes from one of them.
2. **To-do, carried as an asterisk on Fig 5d: the movement control is weaker than the thing it is compared
   with.** A held-out tail built from lick and
   ME-onset times only (no outcome terms), used as the covariate for the value slope, is the comparison of
   equal flexibility. `REFACTOR_PLAN.md` lists it as an open question. If that movement tail removes as much
   of the slope as the reward tail, panel 5d's reading changes; panel 5c (slow part unchanged by licks)
   suggests it will not for lags beyond 15 s.
3. **Panel 4b for DA and NE does not exist.** It is the least processed view of the tail and the only one that
   shows what happens in the first 5 s, where the model has no data (S6 "Filter limits": no kernel is
   estimated before 4.5–5 s).
4. **To-do, carried as a marked caveat on Fig 4: no isosbestic check of the tail.** A decay of seconds after reward and consumption is the timescale on
   which non-dopamine changes in the signal are most plausible. NE having no tail argues against a shared
   artefact of the rig, and says nothing about the NAc fibre.
5. **n differs between panels of Fig 4** (NE 10 mice in panels c, e, f and 9 in panel a and Fig 5; DA 296
   sessions for the kernels and 251 where Q or ME is needed). This stays (n maximised per question); each
   panel states its n, and the DA panels mark the mice that also have NE.
6. **One model for the headline slope.** S6 gives 0.52 → 0.08 (RPE slope on unrewarded trials, 110,461 trials,
   sign reversed); the WIP control gives 0.54 → 0.09 (Q_chosen on all trials, 311,928 site-trials). For a
   pre-cue quantity the outcome split has no meaning; I would use the Q_chosen model throughout section 2 and
   keep the RPE framing for section 3.

---

## 6. Section 3: RPE at the outcome

### Fig 6. NE is graded by RPE within an outcome, and movement accounts for about a third of it

| Panel | Shows, and the point | Source | n | Baseline |
|---|---|---|---|---|
| a | RPE against Q_chosen for rewarded (1 − Q) and unrewarded (−Q) trials, with the bins used in b. Within an outcome RPE is expectation with the sign reversed | RPE mock 1 (`fig_rpe_mock.m1`) | — | — |
| b | Choice-aligned NE by RPE bin, and the pre-cue level by bin. NE is higher after the choice the less reward was expected, in both outcomes; its pre-cue level is the same in every bin | RPE mock 2 (`m2`, `rpe_rachel_psth.py`); to be redrawn with mice as the unit | 10 sites, 9 mice | as recorded |
| c | Lick rate and ME for the same bins, choice-aligned. Licks 0–2 s fall with RPE (−1.57 rewarded, 0/15 positive; −0.79 unrewarded); ME after the outcome has no RPE slope (+0.03, +0.02, n.s.) | slopes: S4 §2 (`fig2_movement`); traces by bin: **new** | 15 mice, 251 sessions, 111,805 trials | as recorded |
| d | What the kernel control does: choice-aligned NE for the highest and lowest bin, the between-trial kernel's prediction for each, and the residual | **new** for this alignment; `rpe_psth.py` (`kernel_cue`) does it go-cue-aligned | 9 mice | as recorded |
| e | RPE slope per mouse, rewarded and unrewarded, with no control, covariates (ME post + pre + licks), the between-trial kernel, and matched trials. Rewarded `post`: 0.291 → 0.226 / 0.187 / 0.258 (matched; 0.307 before matching on its rows), 9/9 with every method. Unrewarded `post`: 0.112 → 0.098 / 0.064 / 0.169 (8–9/9); unrewarded `change`: 0.217 → 0.018 / 0.037 / 0.093, not detected | deck 21 reduced to NE and four methods (`outcome_coding` `fig4_methods`, `window_mouse.csv`), S4 §4 | 9 mice, 105 sessions, 47,233 trials; matching keeps 80 % of trials | **post** primary, `change` beside it |
| f | RPE slope of NE at each time around the outcome, all trials and trials with RT > 0.3 s. The slope is not there before the outcome on rewarded trials: +0.39 at −0.2–0 s on all trials (9/9), +0.01 on RT > 0.3 s | deck 22 reduced to NE (`fig5_timecourse_raw`, `fig5c_timecourse_rt03`), S4 §5 | all: 111,805 trials; RT > 0.3 s: 15,898 trials (14 %), 246 sessions | as recorded (`post`), slope per lag |

Why `post` in panel e: it does not import the pre-cue level's own relation to RPE into the response. `change`
sits beside it because the one place where the convention changes NE's answer (unrewarded trials with
movement controls) has to be visible, not footnoted.

Panel c carries an argument the summary bars hide: on rewarded trials licking falls with RPE while NE rises,
and post-outcome ME has no RPE slope. Measured movement goes the wrong way or nowhere, so it cannot produce
NE's slope; the controls in panel e then say how much variance the two share.

What else could explain it: movement that whole-frame ME and lick counts miss (tongue and jaw kinematics,
whisking above the 20 Hz grid) can remain in every "beyond movement" slope (S4 answer); Q drifts with
engagement within a session and the only drift term is linear trial position.

### Fig 7. DA's within-outcome grading depends on the baseline

| Panel | Shows, and the point | Source | n | Baseline |
|---|---|---|---|---|
| a | Choice-aligned DA by RPE bin. Before the cue DA is higher when more reward is expected (+0.33 z high minus low expectation, rewarded, 15/15; +0.38 unrewarded); after an omission every bin reaches the same level (minimum −0.57 to −0.60); after a reward the response rides on the offset (peak +0.33, the same as before the cue) and the offset is still there at 3–4 s (+0.34, 14/15) | RPE mock 3 (`m3`, left panel), with its annotation fixed | 24 sites, 15 mice | as recorded |
| b | The same traces minus the pre-cue level. The omission dip now looks graded | RPE mock 3 (middle panel) | as a | **change** |
| c | Pre-cue level by bin, with the held-out tail's prediction by bin. The offset in a is the tail of Fig 4 | RPE mock 3 (right panel); the tail by bin is **new** (the rows exist in stage 6 `s5_rows.parquet`) | as a | pre-cue level |
| d | RPE slope of the 0–2 s response per mouse under three baselines (none, held-out tail removed, pre-cue removed), for DA, NE and ME. DA unrewarded −0.245 / +0.172 (13/15) / +0.275 (15/15); DA rewarded: post − tail −0.14 (5/15, p 0.30), `change` 0.011 (n.s.); NE unrewarded +0.094 / +0.165 / +0.204; ME unrewarded +0.004 / +0.158 / +0.209 | RPE mock 4 (`m4`, stage 6 `s5_tc_mouse.csv`), S6 §5(c); deck 31 shows the same for unrewarded trials | 110,461 trials, 251 sessions; DA 15 mice, NE 9, ME 15 | **all three**, side by side |

What the figure can claim: (1) the pre-cue offset is the reward tail; (2) on rewarded trials DA shows no
within-outcome grading under any convention (not detected, n = 15); (3) on unrewarded trials the sign is set
by the baseline.

_Provisional (2026-12-14): this reading is accepted until the panels have been looked at; panels a and d
exist as RPE mock 3 and 4._

What it cannot yet claim: that DA codes RPE on unrewarded trials at +0.17. The tail-removed slope assumes a
new response adds on top of the tail at gain 1; the post level follows the tail with a fitted gain of 0.56 (vs 1,
p 1e-4; S6 §5(c) T7, S4 omission floor). With the gain fitted DA's unrewarded slope is −0.006 (7/15, n.s.), +0.02
corrected for the tail's noise, −0.13 with the pre-cue level as covariate: it lies between −0.13 and +0.09, is not
distinguishable from 0, and +0.18 (gain 1) is the upper bound. Neither a positive nor a negative slope is
established. Panel d should show the slope with the tail as a covariate (fitted gain) and the gain table beside
the three conventions. ME is the check on that assumption and it fails: ME's raw post slope is
+0.004 and its tail-removed slope +0.158, so all of ME's "RPE slope" is the subtracted tail (my arithmetic
from S6 §5(c): the tail's slope at the window is post minus (post − tail), −0.154 for ME and −0.417 for DA).
DA's raw post slope (−0.245) is 59 % of what a fully additive tail predicts. The remaining +0.172 is either
RPE coding or a sub-additive response to the starting level. S4's omission-floor test now favours sub-additivity
(the omission minimum follows the tail at 0.07–0.16 of a unit, the 0–2 s mean at 0.52) without settling it: NE's and
ME's fitted gains are below 1 as well (0.55 / 0.38, 0.29 / 0.09), which a kernel that overstates the within-trial
carry-over would also give.

What else could explain it: a floor on the omission dip (the signal cannot fall further) gives the same three
panels as RPE coding that happens to cancel the tail (RPE mock 3, "Open").

### Section 3 supplement

| Fig | Content | Source | Supports |
|---|---|---|---|
| S15 | All movement controls for NE and DA, both conventions: covariate sets, three kernels, matching variants, the fixed-kernel null | deck 21 in full; S4 §4 (`fig4_methods`, `fig11_matching`, `kernel_null.csv`) | Fig 6e; for DA, that the kernel leaves its slopes nearly as they were |
| S16 | Windows (0.33–1, 0.33–1.5, data-driven), side camera, RT in the nuisance; Rachel's recipe with her window | S4 §10 (`fig10_sensitivity`); `rpe_rachel_psth.py` | Fig 6e holds in every cell for NE rewarded (0.21–0.42) |
| S17 | Slope time courses for DA, NE, ME, both alignments, all trials and RT > 0.3 s, with window tables | deck 22 in full; S4 §5 (`fig5`, `fig5b`, `fig5c`) | Fig 6f; DA's slope before the cue is the constant offset of Fig 7 |
| S18 | NE's rewarded slope with the cue peak as covariate and matched on cue-peak quintile (late window 0.425 `change` → 0.415; matched 0.434 → 0.448) | S4 §8 (`fig8_e3`) | Fig 6: the grading is not carried over from the cue response |
| S19 | Reward-history weights for pre-cue level, `change`, and `change` with tails removed; DA and NE | S6 "What this means…" (`fig5c_history`); S4 §6 | Fig 7: baseline subtraction mirrors past rewards into negative weights |
| S20 | Pair set against site rule for NE unrewarded | S4 §9 (`fig9_pair_vs_site`) | Fig 6e, unrewarded column |

### Section 3 gaps

1. **Fig 6b and 7a use sites as the unit** (mean ± SEM over 10 and 24 sites, Rachel's recipe). They need
   redrawing with session → site → mouse.
2. **Fig 6c's traces and Fig 6d do not exist.** Without 6d the section has no panel that shows a control on
   the data, only its effect on a slope.
3. **The omission floor is tested (S4 supporting, omission floor; S6 §5(c) T7).** The omission minimum follows the
   tail-predicted starting level at 0.07–0.16 of a unit (sub-additive, floor-like); the fitted gain of the post
   level is 0.56. `README.md` and S6 §5 no longer give +0.17 as DA's RPE slope on unrewarded trials: it lies between
   −0.13 and +0.09, not distinguishable from 0, with +0.18 the upper bound. A panel (`supp_floor_slopes.png`) exists.
4. **NE on unrewarded trials before the outcome is undecided**: +0.23 → +0.26 on RT > 0.3 s trials, p 0.13,
   7/9 (S4 §5). Fig 6f should show it as it is.
5. **RPE mock 3's annotation** "pre-cue offset still about half its size at 3–4 s" is wrong for rewarded
   trials (WIP `README.md`, known issue); the slide's own numbers give +0.34 at 3–4 s against +0.33 before
   the cue.
6. **Deck 21 has no per-mouse dots**; `window_mouse.csv` has them.

---

## 7. Cut from the main set

| Item | Where it goes | Why |
|---|---|---|
| deck 07 (go cue and choice by outcome) | S2 | Fig 1b shows the same trials with no-response trials added; choice alignment comes back in Fig 6–7 |
| deck 12: two example-mouse panels, coherence-by-band panel | S4 | Fig 2a is the example; the band panel repeats panel c |
| deck 16 (covariance by entry order) | S7 | Its result is that the split cannot be made; it supports the DA–NE statement, which is supplementary here |
| deck 19 (one session's trials sorted by RPE) | cut | One session's single trials; its printed slopes (−0.21, 0.08, 0.05, −0.17) are the only deck numbers with no module figure behind them (`numbers_check.csv`) |
| deck 20 (pre, post, change by RPE third) | cut | Replaced by traces by bin (Fig 6b, 7a) and Fig 7d; thirds and six fixed bins should not both appear |
| deck 21 as drawn (8 panels, 8 bars each, 128 printed numbers) | S15 | Main keeps NE, four methods, per-mouse dots. Its caption's "DA's [slope] on unrewarded changes survives every control" is the `change` convention that Fig 7 takes apart |
| deck 22 as drawn (DA, NE, ME on one axis with two units) | S17 | Main keeps NE around the outcome |
| deck 24–26 (trial-by-trial coupling) | S7 | Outside the three sections |
| deck 28 | cut | `t4` (tail deck 05) is the later version of the same panel |
| deck 31, deck 32 | Fig 7d; S13 | 31 is contained in Fig 7d; 32 is not needed for the movement question |
| `fig_deck_rpe.py` | delete | Superseded (WIP `README.md`) |
| `rpe_psth.py`, PSTHs by within-outcome thirds | cut | Superseded by the six-bin recipe; keep `kernel_cue` for Fig 3d and 6d |
| tail deck 11 (`fig_tail_summary`: two-exponential fit, stacking, scale) | cut | Fast τ 2.6 s extrapolates below 5 s where the model has no data; its τ values disagree with S6 (section 8, item 4); `CUE_PEAK` and `REWARD_PEAK` are hard-coded |
| tail deck 21's percentages (18 %, 82 %, 93 %) | text only | Ratios of in-sample slopes; the four slopes in Fig 5d say it |
| S1 §3b (four movement kinds) | cut | Superseded by S1 §3; its "unrewarded licking 0.44 z" was mostly the cue response |
| S4 supporting (RPE decoding, M-11) | results documents only | Its answer changes with the convention (rewarded: +0.047 with `change`, +0.029 n.s. with `post`) and the within-block r can be slow co-drift; no main claim uses it |
| S2 §6 transients | results documents only | No main claim uses it |

---

## 8. Inconsistencies between the documents, the deck and the WIP figures

Status after the I-5 rerun (2026-12-17). **Resolved** = the documents now agree, with where and how. **Open** = left
for the figure organization and the decks (I-6, on hold for Matt) or for a choice of one number in the paper; the
documents state both numbers and why they differ. Deck text is not edited (decks are not regenerated until I-6).

**Readings that disagree**

1. **Tail removal.** `README.md` ("the cleanest of the three") and S4 §2 ("the raw post level hides an RPE
   slope under the tail") read ME's tail-removed slope as a real slope. RPE mock 4 reads the same number as
   evidence that tail removal over-corrects ("tail removal is not clean either"). Resolved 2026-12-16 towards the
   mock: the fitted gains are below 1 for DA, NE and ME (0.56, 0.55, 0.29 unrewarded); with the tail fitted ME's
   slope is +0.06 (n.s.) and DA's −0.006 (n.s.; range −0.13 to +0.09) (S4 omission floor, S6 §5(c) T7).
   *Resolved (documents):* `README.md` §4 and §6, S4 answer 3–4 and S6 answer 3 give the same range; "the cleanest
   of the three" is gone from `README.md`.
2. **Does NE depend on the baseline?** RPE mock 5 says no. S4's summary table says NE on unrewarded trials
   depends on the convention once movement is in (`post` positive, `change` not detected).
   *Open (deck):* the documents agree (S4 answer 2, `README.md` §4); mock 5's caption has to follow S4 at I-6.
3. **Does DA follow licking?** `README.md` and S2: "DA goes with licking" (r 0.50). S1 §3: DA does not change
   at between-trial lick bouts (−0.02). Both are right (the 0.50 is licking after reward) and the paper needs
   one sentence that says so. Deck 12 drops the lick-rate pairs, so the deck shows neither.
   *Resolved (documents, I-5):* the sentence is in S2 answer 1 and `README.md` §2 (the licking DA goes with is task
   licking, mostly after rewards; at between-trial lick bouts DA does not change). *Open (deck 12)* until I-6.
4. **How long the mouse moves after a reward.** S1 §2 "about 2 s", S1 §4 "about 3 s", S6 §1 "gone by 13 s",
   tail deck 02 "about 10 s … meet only around 12–15 s". The last cuts trials at the next go cue and is the
   one that looks far enough.
   *Resolved (documents, I-5):* S6 T5 (traces to 10 s, cut at the next go cue) is the reference: licking and ME are
   highest for 2–3 s and stay above the level after no reward for at least 10 s (+0.24 licks/s, +0.18 SD at 5–10 s,
   14/15). S1 §2 and §4 and `README.md` §1 now say so; S6 §1's "gone by 13 s" is marked as the pre-cue level.
   Tail deck 02: *open (deck)*.
5. **Deck 09's caption** ("not to ITI movement") against S1 §3 (biphasic at lick bouts; +0.09, 14/15, at
   movement without licking).
   *Open (deck 09):* the documents agree (S1 §3 and §3c, `README.md` §1: DA's net between-trial response < 0.1 z,
   window-dependent, against matched controls).

**Numbers for the same quantity**

6. **Value slope of pre-cue DA:** 0.52 → 0.08 (S6 §5, tail deck 18) and 0.54 → 0.09 (tail deck 20); tail
   deck 22 uses both in one table. Different model and rows (section 5, gap 6).
   *Resolved (documents):* S6 T1 fixes the Q_chosen model as the pre-cue value slope (0.54 → 0.09; RPE model −0.52 →
   −0.08 only where §5 needs it). Tail decks: *open (deck)*.
7. **Two-exponential tail:** tail deck 11 gives 2.6 s and ≈ 18 s (fit to the mouse-mean kernel); S6 §2 gives
   6.0 s and a median of 94 s (IQR 20–128 s) per mouse. Only the single exponential (6.6 s, IQR 5.4–9.2) is
   stable.
   *Resolved (documents):* S6 T4 tabulates the fits side by side and S6 §2 names the stable one.
8. **Held-out R² of the DA tail:** 0.16 (free kernels, median over mice, S6 §2), 0.17 (two exponentials, tail
   deck 07 and 10), 0.183 (one exponential in seconds, S6 §3). Three models, and mean against median is not
   stated for the last.
   *Resolved (documents):* S6 §2 names each (0.16 median, free kernels; 0.17 two exponentials; 0.183 one exponential,
   mean, median 0.163).
9. **NE's value slope, mice:** tail deck 03 says "0.11, 5/9"; S6 §5(b) gives the RPE slope as −0.110 with 3/9
   positive, which would be 6/9 for the value slope if the model and rows were the same.
   *Resolved (documents):* S6 T1 gives NE's Q-model value slope (+0.107, 5/9) beside §5's RPE-model −0.110 (3/9).
10. **Rewarded / unrewarded trial counts in the same 258 sessions:** 54,025 / 61,098 (tail deck 02, `kept`),
    54,405 / 61,360 (S1 §3), 54,550 / 61,535 (S1 §4). Three trial rules.
    *Open (paper):* each is documented with its rule; the paper quotes one per panel.
11. **DA–NE whole-session r:** 0.209 on 127 sessions (S2) and 0.207 on 106 (S3). Documented; the paper should
    quote one. *Open (paper).*

**n and units** (items 12–20: *open*, for the figure organization, I-6; the stage documents state n, units,
windows and conventions per result, and the I-5 rerun changes none of them)

12. **NE mice:** 9 (S1, S3, S4, S6 §5; site rule with ME), 10 (S2 and S5 pair rule; S6 §1–4 site rule without
    ME). Fig 2 mixes the pair rule (DA–NE, 10) and the site rule (NE–ME, 9) in one panel, which is correct
    and has to be said in the legend. Fig 4 mixes the two site rules; that stays, with n stated per panel.
13. **Example sessions:** 818586_2026-01-20 (deck 06), 800886_2025-09-03 (deck 11), 818586_2026-01-29
    (deck 14), mouse 800886 mean (deck 12), a session of mouse 800886 picked at the 75th percentile of r
    (tail deck 05, 13), and the sessions of deck 19 and 28. Selection rules differ (by eye, closest to the
    median, 75th percentile).
14. **Unit of the SEM:** sites in the RPE mock's PSTHs; mice everywhere else. RPE mock 3 also quotes "349
    sessions, paired", which matches no session count in S4 (251).
15. **In sample or held out:** `variance_table` and `tail_movement_control` fit free gains in sample against a
    held-out tail; S3's covariance and residual r are in sample while its R² are cross-validated.

**Conventions**

16. **RPE bins:** six fixed bins with ≥ 5 trials per session × bin (RPE mock), within-outcome thirds (deck 20,
    S4 §1), linear slope (S4 §3 onward).
17. **Response windows:** 0–1 s minus −1 to −0.2 s (S1 §3, deck 09); 0–2 s as recorded (S1 §2, S4);
    0.5–2 s (S1 §4, ME +1.05); 0.33–1 s (Rachel; S6 kick scaling, baseline-subtracted); ad hoc 0.5–1, 1.5–2
    and 3–4 s (RPE mock 3).
18. **"Pre-cue":** −1 to 0 s (S4–S6) and −1 to −0.2 s (S1 §3's response baseline, the band shaded in
    deck 08).
19. **Licks:** unfiltered in S2, 40 ms refractory elsewhere (documented in S2).
20. **Colours:** rewarded is `#B87F00` in the deck and `#e69f00` in the stage figures; pair colours in
    deck 12 (black, olive, purple) are a third scheme. DA blue and NE vermillion hold everywhere.

---

## 9. Where the baseline convention changes a conclusion

| Result | As recorded (`post`) | Pre-cue subtracted (`change`) | Tail removed | Source |
|---|---|---|---|---|
| DA at the go cue, unrewarded trials, 0–2 s | 0.03 (p 0.45) | 0.25 (p 3e-4) | — | S1 "Old default vs new default" |
| DA RPE slope, unrewarded | −0.212 (1/15) | +0.297 (15/15) | +0.172 (13/15) at gain 1 (upper bound); −0.006 (n.s.) with the gain fitted (0.56); range −0.13 to +0.09 | S4 §3, S4 omission floor, S6 §5(c) T7 |
| DA RPE slope, rewarded | −0.500 (2/15) | +0.011 (n.s.) | −0.14 (5/15, n.s.) | S4 §3 |
| NE RPE slope, unrewarded, with movement controls | 0.06–0.17 (8–9/9) | 0.02–0.09, not detected | +0.165 (no movement control) | S4 §4, S6 §5(c) |
| ME RPE slope | +0.03 / +0.02 (n.s.) | +0.15 / +0.22 (13/15) | +0.19 / +0.16 (13/15) at gain 1; +0.06 / +0.06 (n.s.) with the gain fitted | S4 §2–3, S6 §5(c) T7 |
| DA `change` weights on past rewards | — | −0.045, −0.055, −0.041 (trials 1–3 back), mirrored from the pre-cue level | lag 1 → +0.006; lags 2–6 stay negative | S6 "What this means…" |
| ME beyond DA + NE for RPE, rewarded (decoding) | +0.029 (7/10, p 0.19) | +0.047 (10/10) | — | S4 supporting |
| DA–NE trial coupling, 0–2 s, rewarded | 0.037 (p 0.43) | 0.093 (p 0.014) | — | S5 §2 |
| DA at between-trial events | — | −0.02, −0.05, +0.09, on a falling baseline | not computed | S1 §3 |

NE on rewarded trials is the one RPE result no convention changes (0.18–0.38, 9/9; S4 summary table).

Convention of each main panel:

| Panel | Convention | Reason |
|---|---|---|
| All trace panels (1b, 1c, 3d, 4a, 4b, 6b, 6c, 6d, 7a) | as recorded | The baseline is part of the result in sections 2 and 3 |
| 1d | `change` (0–1 s minus −1 to −0.2 s) | Tests for an evoked response across event kinds with different starting levels; the limit is section 4, gap 2 |
| 2a–d, 3a–c, 3e | none | Continuous z-scored signals; no response window |
| 4c–f, 5a–d | the pre-cue level itself | It is the quantity under study |
| 6e | `post`, with `change` beside it | `post` keeps the pre-cue relation to RPE out of the response; the one place they disagree is shown |
| 6f | `post` per lag | The pre-cue slope is then visible on the same axis as the response |
| 7b | `change` | Shown to demonstrate what the subtraction does |
| 7d | all three | The dependence is the result |

---

## 10. Choices I made

- **Seven main figures (3 + 2 + 2).** Alternative: one figure per section with the rest supplementary. The
  tail needs its own evidence (Fig 4) before it can be used as an explanation (Fig 5, Fig 7).
- **The encoding model and between-trial kernel are main in section 1.** You listed PETHs, correlation and
  coherence; I added Fig 3 because section 3's kernel control needs an introduction and because it is the
  strictest test of the section's claim.
- **Stage 5 and the DA–NE covariance split are supplementary (S7).** They are outside your three sections.
  This drops "DA and NE share little beyond task and movement" from the main claims.
- **Section 2 is framed as "what sets pre-cue DA"**, with movement as one panel, and avoids "value" in the
  claim. This departs from your section title.
- **The DA baseline result is its own figure** (Fig 7) inside section 3.
- **Fig 7 follows the RPE mock's reading of tail removal** (not clean; DA's +0.17 on unrewarded trials is not
  claimed as RPE coding), now in line with `README.md` and S6 (range −0.13 to +0.09, +0.18 the upper bound). The 59 % and "all of ME's slope is the subtracted tail"
  are my arithmetic on S6 §5(c), not stage outputs.
- **`post` is the primary convention for RPE slopes**, `change` beside it; `change` for Fig 1d. Alternative for
  Fig 1d: as-recorded window means, which would make event kinds with different starting levels incomparable.
- **Six fixed RPE bins for traces, the linear trial model for slopes.** The bins are the co-authors'
  convention and show outcome × expectation at a glance. Alternative: within-outcome thirds (equal trial
  counts per bin).
- **Q_chosen on all trials as the model for section 2's slope**, RPE within outcome for section 3.
- **Site rule (changed after review, 2026-12-14):** I first proposed stages 1–4's rule everywhere (NE 9 mice).
  Matt's rule is to maximise n for each question. I have no argument for restricting DA analyses to sessions
  with NE or ME beyond the within-animal reading of DA–NE contrasts, which marking the shared mice covers.
- **Per-mouse dots in every summary panel**, which means redrawing deck 21 and the mock's PSTH summaries.
- **Offsets, with NE's transfer R², in Fig 3e**; DA's transfer R² in the supplement because it depends on the
  fit set and on lead weights.
- **RPE decoding, transients and the four-movement-kinds view are left out of the paper's figure set** and
  stay in the results documents.
- **Isosbestic controls are listed as gaps for sections 1 and 2** although they lie outside the stage outputs;
  I did not look at `fip-controls`.
- **I read the two working decks** (the claude.ai artifacts named in the WIP `README.md`) for their slide text
  and numbers, since several WIP results are written down nowhere else. I did not see the WIP figures
  themselves: they are in `scratch/dane/` on Code Ocean, not in the repo, so panel descriptions for `t*`,
  `h*` and `m*` come from the slide text and the code.
- **Supplementary figure numbers (S1–S20) are placeholders** for grouping, not a proposed final order.
- **Branch and location:** `remote/dane-figure-plan` in a worktree at `.claude/worktrees/dane-figure-plan`,
  so your checkout of `remote/dane-movement` and its uncommitted change to `code/make_me_example_clip.py`
  were not touched.

---

## 11. Built 2026-12-14: what exists and what changed against this plan

The seven figures are drawn: `docs/dane_results/figures/paper_2026_12/fig1.png` … `fig7.png` (composed) and
`fig1a.png` … `fig7e.png` (one panel each; PNG and SVG). Code: `code/dane/fig/paper_2026_12/fig1.py` … `fig7.py`
with `paper_style.py`; the six new panels are computed by `panel_3d.py`, `panel_4b.py`, `panel_6c.py`,
`panel_6d.py`, `panel_7c.py`, `panel_floor.py` (report: `new_panels_report.md`). Slides:
`build_slides.py` (one or two panels per slide, on the layouts of an existing talk file).

To redraw, from `code/dane` with the stored tables at `$DANE_SCRATCH` (default `/root/capsule/scratch/dane`):
`python -m fig.paper_2026_12.fig1` … `fig7`. Images go to `scratch/dane_paper/figures/`.

Changes against sections 4 to 6:

- **RPE groups (Fig 6b–d, 7a–c).** Trials are now sorted by outcome first, then into thirds of RPE
  (`rpe_rachel_psth.rpe_group`). Before, unrewarded trials with Q_chosen = 0 fell into the lowest rewarded group
  (7–9 % of it). DA's pre-cue offset on rewarded trials is +0.35 with the new groups (was +0.33).
- **Fig 3d.** The movement model reproduces NE's level after the go cue, not its trace: the first peak is about
  0.45 z above the prediction (0–2 s: NE +0.11, 8/9; DA +0.56, 15/15).
- **Fig 6c.** With the regrouped trials licking falls with RPE in both outcomes on the 9 NE mice (rewarded 4.97 /
  4.91 / 4.52 licks/s, highest − lowest −0.45, 0/9; unrewarded −0.25, 1/9); ME +0.03 and +0.01, n.s. (Lick rate
  per 50 ms bin without smoothing since 2026-12-14; with the earlier 0.5 s centred running mean: 4.68 / 4.62 / 4.24,
  −0.43 and −0.24.)
- **Fig 6d.** The movement model predicts 36 % (rewarded) and 46 % (unrewarded) of NE's difference between the
  highest and lowest RPE group.
- **Fig 7c.** The prediction from past rewards gives 89 % of DA's pre-cue difference between groups.
- **Fig 7e (new panel, section 6 gap 3).** After an omission DA's minimum is the same in every fifth of the
  predicted starting level (−0.88 to −0.84 z; +0.04, 9/15, p 0.08) while the level before the outcome rises by
  0.34 z (15/15). The provisional reading of Fig 7 stands on this panel. A lower limit of the sensor gives the
  same picture.
- **Fig 7d.** DA on rewarded trials has a slope of −0.54 as recorded (the pre-cue offset), −0.14 and −0.01 with a
  baseline subtracted (n.s.). "No grading under any convention" in section 6 should read "no positive slope".
- **Fig 7a.** The omission minimum is −0.59 to −0.61 z (plan: −0.57 to −0.60). The plan's "peak +0.33" for
  rewarded trials could not be reproduced from the stored traces and is not on the figure or the slides.
- **Fig 5b** 0.30 recorded at 5–8 s (plan 0.31). **Fig 5d** has 159,071 DA site-trials (311,928 counted every
  signal).
- **Fig 4b** cuts off the first peak of DA and NE to show 2–20 s. **Fig 4f** uses runs of exactly 6 at each end
  (the stored per-mouse table), where the working figure pooled 6 or more.
- **Not done:** marking in DA panels the mice that also have NE; the fit-time diagram of Fig 3c is a simple strip;
  Fig 5a/5b pool trials within mouse as the working script does (session → site → mouse gives DA's top bin 0.074
  above the prediction instead of 0.061); supplementary figures.

## 12. Second pass 2026-12-14: slide scaffolding, two changed readings, two new analyses

Slides (`build_slides.py`): an outline slide opens each of the three sections; every slide has a main point in
its notes; 18 slides carry a transition (a question in a box on the slide, the longer version in the notes); the
two models each have a description slide, and the three movement controls of Fig 6e a diagram slide.

Panels drawn for the slides only (not in the assembled figures; names in `figures/paper_2026_12/`):

- **`fig3c_example`** (`fig3.panel_c_example`). The between-trial movement model for one session
  (818586_2026-01-29): motion energy, lick rate, NE and DA recorded and predicted, fitting time shaded. The one
  session is fitted in the figure script with `shared.movement_kernel`.
- **`fig4_trials_seconds`** (`fig4.panel_trials_seconds`, from `precue_state/svt_raw_cells_per_mouse`). DA before
  the go cue by seconds and by trials since the last reward. At fixed seconds the slope per trial is −0.002 (10/15
  negative, p 0.49); at fixed trials DA falls with time in 15/15 mice (S6 §3).
  Over the plotted cells (`fig4.trials_seconds_shares`, per mouse, 19–26 cells each counted once): time bin alone
  accounts for 0.87 of the variation between cells, trial number alone 0.41, both 0.94 (time > trials 15/15). The
  stored left-out-session predictions against the cells: decay in seconds 0.85, decay in trials −0.18 (below 0 in
  10/15 mice; seconds better 15/15). Added to the other label: time 0.52 (0.30 with time labels shuffled), trial
  number 0.07 (0.04 shuffled, 11/15, p 0.035). The slide quotes these in place of the single-trial held-out R²
  (0.19 against 0.14), which is small because most trials sit where the two clocks agree.
- **`fig4_exponential`** (`fig4.panel_exponential`, from `precue_state/impulse_taus`). The reward trace with each
  mouse's one- and two-exponential fit; one exponential: τ 6.6 s (median, IQR 5.4–9.2). Held-out R² (mean over
  mice): free shape 0.191, one exponential 0.183, two 0.192.
- **`fig6_shared`** (`panel_ne_partition.py`, new). NE's response 0–2 s after the outcome, per mouse and outcome,
  site and session means removed: R² by the movement model's predicted response, by RPE, and by both. Rewarded:
  movement 0.316, RPE 0.036, both 0.333; movement only 0.297, shared 0.019 (8/9, p 0.07), RPE only 0.018 (9/9).
  Unrewarded: movement 0.484, RPE 0.008, RPE only 0.002. 47,233 trials, 105 sessions, 9 mice.
- **`fig7_joint_traces`, `fig7_joint_slope`** (`panel_joint.py`, new) and **`fig7_schematic`** (drawn, no data).
  The past-reward level evaluated at every moment of the trial (each mouse's traces summed over the outcomes before
  the trial's go cue; fitted on all the mouse's sessions, so not held out). Slope of DA on that level over trials:
  unrewarded 0.97 before the trial (−2 to −1 s from the outcome), 0.18 in the dip (0.5–1.5 s), 0.86 late (3–5 s;
  15/15). Highest minus lowest expected-reward group, unrewarded: recorded 0.41, 0.05, 0.22; past rewards 0.36,
  0.28, 0.24. Rewarded: slope 1.02, 0.83, 1.56; recorded 0.39, 0.28, 0.40 against 0.34, 0.27, 0.22 predicted.
  110,422 trials, 251 sessions, 15 mice.
  The dashed level leaves out the trial's own outcome, so on rewarded trials DA sits above it by that reward's
  trace. A second prediction adds the own outcome's trace from 5 s after the outcome (the model's first lag; it
  has no value earlier) and the window now runs to 8 s. At 5–8 s after a reward: recorded minus the earlier
  outcomes 0.35 z (15/15); recorded minus earlier + own 0.02 z (10/15, p 0.21). By group, high to low expected
  reward: +0.08, +0.02, −0.04 z; high minus low 0.12 z (14/15, p 0.0001), the same leftover as Fig 5b's 0.15 z.
  Unrewarded at 5–8 s: 0.05 z without and 0.01 z with the own outcome.
  The window was then extended to 15 s (traces are cut at the next go cue: half the trials reach 7.6 s, a
  quarter 10 s, 7 % 15 s; a mouse's value needs 20 trials of the group at that time, a time point 12 mice). At
  8–12 s after a reward: recorded minus the earlier outcomes 0.19 z (15/15), minus earlier + own 0.00 z; high
  minus low expected reward 0.03 z (p 0.15). After an omission the groups are 0.06 z closer than predicted at
  8–12 s (13/15, p 0.003). The slope of DA on the level from earlier outcomes falls after 5 s: unrewarded 0.86
  (3–5 s), 0.75 (5–8 s), 0.61 (8–12 s; below the 3–5 s slope in 13/15, p 0.0006), 0.56 (12–15 s); rewarded
  1.56, 1.29, 0.96, 0.88. Not tested: whether that is the selection of trials with long gaps or errors in the
  predicted level.

Both new analyses were computed on a laptop from `s5_rows.parquet`, the session records and the stored traces.
They have not been rerun on Code Ocean.

Changed readings:

- **Fig 5b** now shows recorded minus predicted under the traces. The earlier title ("expected reward adds
  little") was wrong for the first bin: between the high and low expected-reward thirds 0.30 z is recorded at 5–8 s
  and 0.15 z predicted, so 0.15 z remains (15/15, p 0.0001). From 8 s on the remainder is within ±0.02 z (p 0.36
  to 0.95).
- **Fig 7a, the late divergence of the unrewarded groups** is the past-reward level returning after the dip (above).
  Section 6's reading of Fig 7 gains one statement: DA carries the past-reward level except during the omission dip.
- **Open, same direction in two places:** after a reward DA is higher with higher expected reward by more than the
  summed traces predict (0.15 z at 5–8 s before the next cue; 0.18 z at 3–5 s after the outcome). Not tested:
  a larger trace after an expected reward, traces that do not simply add, licking (which rises with expected
  reward after a reward, Fig 6c).

## 13. Supplementary analysis 2026-12-14: laterality

(2026-12-17, I-9: rerun on Code Ocean, every number below reproduces; the computation is now stage 6's tail
section T9, `stage6_precue_state.md`.)

The paper averages the left and right lateral-NAc sites of a mouse (9 of 15 DA mice have both; 129 of 251
sessions have both recorded). `panel_laterality.py` tests whether that is safe and whether a site depends on the
side of the choice; `figS_laterality.py` draws it. Rows: stage 6 section 5's comparison rows with a left or right
choice (DA 110,461 trials, 24 sites, 15 mice; NE 46,657 trials, 10 sites, 9 mice). Nothing is refitted from the
stages; computed on a laptop from `s5_rows.parquet` and the session records, not yet rerun on Code Ocean.

**A. The two sides carry the same signal** (9 mice, per session then mouse). Left–right correlation: whole-session
trace 0.93; across trials, level before the go cue 0.90, response 0–2 s 0.96, response minus level before 0.95
(each 9/9 mice above 0.8).

**B. The main slopes are the same on each side** (per site and session, then site; left, right, left minus right,
correlation across the 9 mice):

| measure | left | right | left − right | p | r across mice |
|---|---|---|---|---|---|
| level before go cue on expected reward | 0.47 | 0.51 | −0.04 | 0.57 | 0.91 |
| level before go cue on the past-reward prediction | 0.96 | 0.97 | −0.02 | 0.43 | −0.19 (range 0.8–1.1) |
| expected reward with past rewards in the model | 0.07 | 0.11 | −0.04 | 0.50 | 0.69 |
| response on RPE, rewarded | −0.53 | −0.59 | 0.06 | 0.43 | 0.96 |
| response on RPE, unrewarded | −0.24 | −0.28 | 0.03 | 0.65 | 0.85 |

**C. Choice side** (contra minus ipsi per site and session, then site, then mouse). In a mouse with one site,
contra against ipsi is also right against left; in a mouse with both sides the two sites have opposite contra
sides, so the mouse mean removes a spout or lick-direction effect.
- DA, mice with both sides (9): no measure differs. Level before the go cue 0.00 z; response 0–0.5 s 0.05
  (rewarded) and 0.01 (unrewarded); 0.5–2 s 0.06 and 0.00; RPE slopes −0.01 and −0.01; slope on expected reward
  −0.05; coefficient of the contra spout's expected reward minus the ipsi spout's −0.02 (all p ≥ 0.07).
- DA, all 15 mice: one nominal difference among 11 measures, the 0.5–2 s response after a reward, 0.17 z larger
  after a contra choice (11/15, p 0.018, uncorrected). It comes from the six mice with one site (0.35 z, 5/6,
  p 0.09; left sites +0.36, right sites +0.31) and is 0.06 z in the mice with both sides. With six mice it cannot
  be told apart from individual spout preferences.
- The RPE slopes and the slopes on expected reward and on past rewards do not differ by choice side in any set
  of mice (all p ≥ 0.18 in all 15 mice).
- NE (9 mice, 8 with one site, 9 of 10 sites left, so contra is the right spout): no difference in any window
  (−0.01 to 0.04 z, p ≥ 0.35) or slope (p ≥ 0.49).

Reading: averaging the two sides of a mouse is safe for the measures the paper uses. The one place to watch is
the late reward response in the six one-site mice.

## 14. Lick rate around events: no smoothing (2026-12-14)

(2026-12-17, I-9: now the default of stages 4 and 6; panels 4b and 6c read the stored tables.)

The lick rate in the event-aligned panels (Fig 4b, Fig 6c) was a 0.5 s running mean centred on each sample. Averaged
around the outcome it showed licking from about 0.2 s before the choice, which the raw lick times do not contain
(no lick in the 1 s before the choice lick on 39,368 responded trials, every third session). Both panels now use
licks per 50 ms bin without smoothing (`common.lick_rate`): 0 before the choice, the choice lick alone 20 licks/s
in the bin at 0, then the ~7 Hz lick rhythm. Fig 4b's lick axis is cut at 12 licks/s like its DA and NE peaks.
Numbers that move (window means include the whole choice lick now): Fig 4b rewarded − unrewarded lick rate
−2–0 s 0.034 → 0.020, 0–2 s 3.37 → 3.42, 2–5 s 0.71 → 0.69, 5–10 s 0.24 → 0.24, 10–20 s 0.08 → 0.07; Fig 6c as
above. DA, NE and ME are unchanged. Both panels were recomputed on the laptop; `panel_6c` reads stage 4's trial set
from `s5_rows.parquet` there (same 47,233 trials). The old tables are kept in `paper_panels_smoothed_licks/`.
The whole-session lick trace of Fig 2a (a stage table) and the movement model's input (unsmoothed counts) are
unaffected.

## 15. Switch against stay (2026-12-14)

(2026-12-17, I-9: rerun on Code Ocean, the tables reproduce. Now stage 4's supporting section "switch against stay"
and stage 6's T8, with controls for the previous outcome, the past-reward tail, movement and licks, and the checks of
`docs/dane_reorg/check_figplan_analyses.md`; this section carries the capsule numbers. Details:
`stage4_outcome_coding.md`, "Supporting: switch against stay"; `stage6_precue_state.md`, T8.)

Rows: stage 4's trial set (stage 6's `s5_rows.parquet`) and the session records. Switch = the choice differs from the
last responded trial's (stage 6's `trial_outcomes` rule). Mice switch on 9.1 % of trials (trials pooled; 3.6–15.1 %
per mouse; 11.8 % after no reward, 6.1 % after a reward). On a switch the model's expected reward of the chosen side is
low (0.07 against 0.43 on stay trials), so within rewarded trials switch and RPE correlate 0.53 (per mouse; 0.55 site-trials
pooled).

**1. Switch on this trial, added to stage 4's trial model** (per site and session, cells with ≥ 5 switches and
≥ 2 per outcome: DA 230 of 251 sessions, 15 mice; NE 96 of 105, 9 mice). Window 0–2 s. Mean over mice (mice
positive):

| | DA rewarded RPE slope, as recorded | DA rewarded, minus level before cue | DA unrewarded, as recorded | DA unrewarded, minus before | NE rewarded, as recorded |
|---|---|---|---|---|---|
| no switch term | −0.51 (2/15) | 0.01 (8/15, p 0.76) | −0.24 (1/15) | 0.27 (15/15) | 0.29 (9/9) |
| + switch, switch × reward | −0.35 (5/15) | 0.23 (12/15, p 0.04) | −0.24 (1/15) | 0.29 (15/15) | 0.23 (9/9) |
| + movement | −0.27 (4/15) | 0.22 (11/15, p 0.01) | −0.13 (4/15) | 0.38 (15/15) | 0.23 (9/9) |
| + movement + switch, switch × reward | −0.19 (6/15, p 0.15) | 0.37 (13/15, p 0.001) | −0.13 (3/15) | 0.40 (15/15) | 0.20 (9/9) |

- Relative to the model's RPE, DA's reward response on the first trial after a switch is smaller (−0.24; −0.14 to
  −0.16 matched on Q_chosen and the previous outcome; about a third of that when switching back to a recently visited
  side; about 60 % of it goes with fewer licks). From the second trial on it is absent. A wrong Q for the newly
  chosen side and a smaller response cannot be told apart here. Numbers: switch × reward −0.24 as recorded (0/15),
  −0.23 minus the level before (0/15); with the previous outcome −0.20 (1/15), the tail −0.18 (2/15), both −0.17
  (2/15, p 3e-4); with window licks −0.095 (4/15, p 0.004), with movement (window ME, pre-cue ME, licks) −0.093 (4/15,
  p 0.026), movement + tail −0.04 (5/15, n.s.) as recorded and −0.11 (3/15, p 0.007) minus the level before; matched
  on Q_chosen bins −0.16 (3/15, p 0.007), also on the previous outcome −0.14 (4/15, p 0.03); first / second / third
  trial on the new side −0.22 (1/15) / +0.08 / +0.05, second and third also absent where Q < 0.3; switch back to a
  side left 1 or 2 trials ago −0.09 / −0.07 (3/15) against −0.27 (0/15) for a side not recently visited. Rewarded
  switch trials have fewer licks (9.1 against 9.9) and DA rises with licks (+0.12 per lick, 15/15). Raw means per
  mouse, rewarded trials: response 0.81 z after a switch against 1.20 after a stay (Q 0.07 against 0.51). Unrewarded
  trials: no switch effect (+0.02, n.s.).
- **DA's rewarded RPE slope depends on the model.** As recorded / minus the level before: no covariates −0.51 / +0.01;
  tail alone −0.20 (5/15, p 0.02) / −0.11; switch terms alone −0.35 / +0.23 (12/15, p 0.04); tail + switch terms
  +0.006 (9/15, n.s.) / +0.12 (9/15, n.s.). Tail, switch and RPE are collinear on rewarded trials (RPE = 1 − Q;
  r(switch, RPE) 0.55, r(tail, RPE) −0.52), so the rewarded slope is not identified separately from them. This agrees
  with stage 4's gain table (−0.198 is the tail-only model). The statement "on rewarded trials DA shows no positive
  RPE slope with any baseline" holds with no covariates and with the tail alone and fails with the switch terms
  (minus the level before: +0.23; +0.37 with movement).
- NE's RPE grading is unchanged (0.29 → 0.20–0.30 as recorded in every set, 8–9/9); no switch effect at the outcome.
- **Alternative explanation:** on a switch the model's value of the chosen side may be wrong; a mouse that switches
  may expect reward on the new side, so its RPE is smaller than the model's. The matched and switch-back checks say
  at least some of the term is the model's Q.

**Level before the go cue** (Fig 5d's regression, `s5_ok` rows, stage 6 T8): the slope on expected reward does not
depend on the switch term (DA 0.53 → 0.57; with past rewards 0.09 → 0.11). DA is 0.09 z higher before a switch at equal
expected reward (15/15), 0.02 with past rewards in the model (13/15, p 0.01), 0.023 (14/15, p 0.007) with past rewards
and pre-cue ME: the chosen side's low value on a switch understates the reward rate that the past rewards carry. NE is
0.08 z higher before a switch (8/9, p 0.01; 0.08 with past rewards), but not with pre-cue ME in the model: −0.03 (1/9,
p 0.04), under every form of ME tried (clipped, log, binary, rank). Pre-cue ME is NE's strongest pre-cue term (+0.77 to
+0.81, 9/9; trial-level r 0.62 against 0.03 for DA) and also takes NE's pre-cue Q slope (+0.07 → −0.08, 2/9).

**2. Switch on the next trial** (per mouse logistic regression within outcome: switch next ~ expected reward +
rewards 1 and 2 trials back + position + response; response z-scored within site and session; coefficient =
log-odds per SD; median 183 (DA) and 97 (NE) switches after a reward per mouse, 449 and 369 after no reward):

| | after a reward | + movement | after no reward | + movement |
|---|---|---|---|---|
| DA 0–2 s | −0.46 (0/15, p 0.0001) | −0.29 (3/15, p 0.004) | −0.25 (3/15, p 0.01) | −0.38 (1/15, p 0.0004) |
| NE 0–2 s | −0.03 (4/9, n.s.) | 0.19 (7/9, n.s.) | +0.20 (9/9, p 0.004) | +0.13 (8/9, p 0.02) |
| NE 0.5–2 s | −0.03 (n.s.) | 0.21 (n.s.) | +0.22 (9/9, p 0.004) | +0.17 (8/9, p 0.01) |

- A larger DA response predicts staying, after both outcomes, beyond the model's value and the last two rewards,
  and with movement in the model. Pooled over outcomes −0.51 (0/15); with this trial's outcome as a covariate −0.37
  (0/15), so it is not "reward → stay". (Row rule: one row per mouse × trial, response z-scored within site × session
  and averaged over the mouse's sites, rows with the movement terms finite; the check's own site averaging gives 1/15
  positive after a reward where this gives 0/15.)
- A larger NE response after no reward predicts switching (9/9), also with movement; after a reward NE predicts
  nothing.
- Not done: a held-out (cross-validated) version; reward history beyond two trials (the past-reward model's
  prediction could replace R1, R2); the response's timing relative to the next go cue.

## 16. Comparison with Su et al. (Nature 2026) (2026-12-14, laptop run, `panel_su_compare.py`, `figS_su_compare.py`)

The paper's tests on our data, then with the terms the paper left out. Per site x session, mouse means, Wilcoxon over
mice. 15 DA mice (251 sessions), 9 NE mice (105 sessions); ignored go cues: 11,854 DA, 4,228 NE rows.

1. Switch at the go cue, mean 0-0.75 s (the paper's axon window), switch minus stay (z):

| model | DA | NE |
|---|---|---|
| switch alone (paper) | 0.05 (8/15, p 0.39) | 0.13 (9/9, p 0.004) |
| + log RT | 0.24 (13/15, p 0.001) | 0.13 (9/9, p 0.004) |
| + expected reward, position | 0.54 (15/15, p < 0.001) | 0.13 (9/9, p 0.004) |
| + outcome, RPE | -0.04 (6/15, p 0.33) | 0.05 (8/9, p 0.02) |

   Minus the level 1 s before the cue, NE switch alone is 0.09 (7/9, p 0.07). Switch trials are slower: RT switch
   minus stay 93 ms (DA sessions, 15/15) and 117 ms (NE sessions, 9/9). The paper's NE switch effect reproduces and is
   not a reaction-time effect; part of it is the higher level before the cue, and a little survives outcome and RPE.
   DA has no switch effect beyond value, outcome and RPE.
2. Level 2 s before the go cue, ignored minus responded: NE +0.11 (6/9, p 0.25, n.s.; the paper's axons: higher
   before ignored), DA -0.12 (1/15 positive, p < 0.001). Pre-cue switch term with the previous trial ignored and log
   RT added: NE 0.070 (9/9, p 0.004), DA 0.029 (14/15, p 0.004), unchanged from 0.071 and 0.025. (2026-12-17: NE's pre-cue switch term
   does not survive pre-cue ME, section 15 and stage 6 T8; this model has no ME.)
3. (2026-12-17: depends on unstable fits. The per-session logistic fits are near separation in some sessions; on
   Code Ocean 2 sessions are singular and dropped and 11 do not converge, and the slopes move in the second digit
   between machines (NE rewarded 0.29 laptop / 0.30 capsule; DA unrewarded p 0.026 / 0.015). Quote to one digit:
   NE all 0.4, rewarded 0.3, unrewarded 0.1; DA all 0.3, rewarded −0.2, unrewarded −0.3.)
   Change in choice likelihood (the paper's Fig. 6h measure; P(c(t)) from a per-session logistic fit on Q_right -
   Q_left in place of the paper's Q-learning softmax). Slope of DeltaL on the outcome response, per mouse: NE all
   trials 0.41 (9/9), rewarded 0.29 (9/9), unrewarded 0.08 (8/9, p 0.012); DA all 0.27 (13/15), rewarded -0.23
   (1/15), unrewarded -0.25 (3/15, p 0.026). DeltaL is computed from the choice and reward history only (the next
   choice does not enter), so it tracks RPE (paper Fig. 6c, rho 0.84); these slopes repeat the RPE slopes (DA
   negative within rewarded trials as recorded), and differ from section 15's next-switch test, which uses the actual
   next choice beyond expected reward and the last two rewards.

## 17. Figure decisions (Matt), recorded as they are made

Decisions on the open figure questions (the figure decisions page, 2026-12-16). 1 and 2 are drawn; from 3 on the
decision is recorded here and drawn once in the figure pass, after the review fixes (`docs/dane_review/`) are in the
stored outputs. Previews: `scratch/dane/fig7_decision3/` (with the scripts that drew them).

| # | Question | Decision | State |
|---|---|---|---|
| 1 | Fig 4b: how far to draw | Original style, x axis to 12 s (2026-12-17). Caption: NE and motion energy converge by 12 s, DA stays higher; lick rate is still +0.10 licks/s at 12–14 s | drawn (`6aa0e5b`) |
| 2 | Fig 5d: the movement comparison | Two movement columns in the reward model's form added; the other tail variants to the supplement (2026-12-17). Open: drop the sixth column; variants as figure or table | drawn (`6aa0e5b`) |
| 3 | Fig 7: how to show the baseline dependence | (2026-12-19) **7d:** keep the three-column layout; the middle column becomes "past rewards as a fitted covariate" for both outcomes, the share fitted per outcome and signal and printed under each column; all three columns from stage 6 T7 (`t7_gain`, `t7_gain_mouse`: `tail k=0`, `tail covariate`, `precue k=1`). DA unrewarded −0.01 (7/15, n.s., share 0.56), rewarded −0.20 (5/15, p 0.018, share 0.79); NE +0.13 / +0.29; ME +0.06 / +0.06 (both n.s., shares 0.29 / 0.09). **7e:** stays, redrawn on one axis as each measure's change from its lowest fifth per mouse (level before the outcome +0.34 z, 15/15; lowest level 0–2 s after +0.04 z, 9/15); absolute levels in the caption. **New panels:** DA through the trial, traces and slope (`fig7_joint_traces`, `fig7_joint_slope`), added, not replacing e; the analysis moves from `panel_joint.py` into stage 6 with a held-out predicted level. **Supplement:** the gain plot (slope against the share of the tail removed) | recorded; previews only |
| 4 | Time since the last reward: does it appear | (2026-12-19) Supplement, for now, as the difference plot: outcome-aligned DA and NE as recorded, each gap group minus the mean of the four groups per mouse, rewarded next to unrewarded (preview `scratch/dane/fig_decision4/gap_difference.png`, from stage 4 supp `gap_traces`, `kind == "raw"`). Shortest minus longest gap, DA: before +0.42 / +0.41 (rewarded / unrewarded, 15/15), 0.5–1.5 s +0.34 / +0.07, 2–3 s +0.44 / +0.15; NE higher after long gaps (−0.30 / −0.20 at 2–3 s). The tail-subtracted version is not shown. In the figure pass the subtraction becomes a stored table of stage 4 supp | recorded; preview only |
| 5 | Switch against stay: figure, sentence or part of the RPE section | (2026-12-19) Supplementary control figure as it stands, with panel d replaced by the check's result: the deficit on rewarded switch trials as controls are added (none −0.24, 15/15; matched on Q_chosen and previous outcome −0.14, 11/15; + lick count −0.09, 11/15; movement terms + reward tail −0.04 n.s., 10/15), from stage 4 supp `switch_check_*` / `switch_matched_*`; one sentence in the RPE section; NE's pre-cue switch term is not shown as an NE result (gone with pre-cue ME, +0.08 → −0.03). The whole analysis is a to-do for a closer look (plan §7 item 12) | recorded; draft `switch_checks.png` only |
| 6 | Reverse model (ME from task events, licks, DA, NE): main panel or supplement | (2026-12-19) Supplement, one sentence in the text of Fig 3. Redraw for the supplement: mice as the unit in every panel (the first panel of `reverse_r2.png` shows 106 sessions with a mean ± SEM over sessions; draw the 10 mouse means with SEM over mice, as the tables report); the eight "null" columns become one grey band at the shifted-signal chance level (medians −0.001 to −0.002) with the numbers in the caption; labels spelled out ("task events + licks" for E+L) | recorded; working figure only |
| 7 | No-movement control window; still times in Fig 1 (review item FIG1-1) | (2026-12-19) **Fig 1c–d:** the matched still times (no ME onset or lick within −1 to +1 s, the default window) are added as a fourth trace in c and a seventh column in d, dark grey (preview `scratch/dane/fig1_decision7/fig1cd_still.png`). DA at still times +0.05 z (14/15), a slow course shared by every between-trial event type; NE −0.08 (2/9). **Supplement:** both windows (−1 to +1 s, −2 to +3 s), without the "minus still times" columns: per event type the response, and the still times of each window. Text states what holds under both: NE rises at every between-trial movement, DA stays within 0.1 z of still times | recorded; preview only |
| 8 | DA–NE correlation by timescale (S7): estimator and slowest band | (2026-12-19) The stored 2–10 min values came from a filter start-up artefact set by the edge samples (investigation: `scratch/dane/review_fixes/band_edges/`; review item BAND-1), so the stored "−0.09, p 0.01, survives movement" is not reported. The band correlation is the multitaper estimate in all five bands. **Slowest band: 2–10 min, mouse level only.** Rule (Matt): the smallest correlation worth reporting is r = 0.1 at the mouse level, so a mouse's mean needs a chance spread of about 0.05 or less (per-session spread ≈ 1/√(2·bandwidth·session length) = 0.13 at 75 min; 7 of 10 mice meet it, 809491 (2 sessions), 815334 (4) and 816214 (5) do not). Nothing slower than 10 min is estimated within a session (power, and periods beyond about a seventh of the session are not separable from its trend); session-long changes such as satiety need an across-session design (to-do). Reporting: no "sessions beyond the shift null" count for 2–10 min; per-session counts only from 30 s–2 min and faster; the detectable r printed under each band; the three low-session mice marked (weighting to be shown both ways) **Revised 2026-12-21 (Matt):** the 2–10 min band is dropped from the main analysis and the multitaper is no longer the main estimator. Slowest band: 30 s–2 min; all four remaining bands use the plain band-pass filter with the edge samples removed (filter and multitaper agree to about 0.01 there). The 2–10 min band is kept as a supplementary negative result, mouse level only, filter and multitaper side by side, the multitaper described as a control for the filter's edge dependence (multitaper: −0.020 with events, licks and ME removed; −0.091 with events and licks removed; 0.105 raw, p 0.28; none reaches r = 0.1 with support across mice) | recorded, revised 2026-12-21; on the review-fixes branch (rerun 3); to draw in the figure pass |

All eight decisions are recorded. Small open points: Fig 5d's sixth column (drop or keep); the tail variants in the
supplement as figure or table; the name "matched stillness" in T10 ("pre-cue movement matched" is more accurate).

Open from the code review (Matt, 2026-12-19), to decide at the review of rerun 2 with the numbers shown per analysis:
**auto water** may be treated differently by situation (excluded in some analyses, counted as reward in others) instead
of the single rule H-1; the review-fixes branch is preparing a table of how each analysis treats those trials (578
relabelled: 492 with a response, 86 without; the behavioural model's Q and RPE never saw them). **Fig 6e, first trial of
a session**: drop it by rule, fit the no-covariate version on all trials, or start the session grid earlier. **Stage 4
site rule**: stay on the sessions with movement data (9 NE mice) or widen the signal-only sections (10). **Window means**
need 90 % of their samples (threshold chosen by Claude). **Switch history**: the first run of a session keeps "4 or more"
from its 4th response on (builder's choice, checked as sound).

Decided at the review of rerun 2 (Matt, 2026-12-21), implemented on the review-fixes branch as rerun 3: **auto water**:
the handling shown stands (delivered auto water counts as reward; auto-water trials are out as trials and in as events
and reward history; no trials are dropped from history fits because the behavioural model never saw auto water; Su ΔL
stays on earned reward as shown, with the delivered version beside it). **Fig 6e, first trial**: the session grid starts
30 s before the first go cue, so the measured motion energy is used and no trial is lost; photometry before its first
stored row (about 1 s before the first cue in all 296 sessions) stays missing. **Window means**: 90 % confirmed.
**Lick rate**: one step only (a bin or a smoothing window, never both). Fits use licks per 50 ms sample, unsmoothed.
The zero-lag lick correlations of Fig 2d use a Gaussian (SD 0.1 s) placed on each lick time; the example trace draws
licks as ticks; the lick peak-lag rows are dropped. Event-aligned lick-rate curves are histograms of lick times with a
bin edge on the event and no smoothing (to apply in the figure pass). Also accepted as they stand (Matt, 2026-12-21):
stage 4 on the sessions with movement data (9 NE mice); auto-water samples masked in the RPE fits; unknown switch
history treated as missing (the first run of a session counts as "4 or more" from its 4th response on).
