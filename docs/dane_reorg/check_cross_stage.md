# Cross-stage consistency check of the six results documents

_2026-12-12. Read-only check of `docs/dane_results/stage1_signals_overview.md` to `stage6_precue_state.md`, against
`docs/dane_consolidation.md` and `code/dane/README.md`. Branch `remote/dane-c-check-xstage`, from
`remote/dane-consolidation`. Values were compared in the documents; a few were also read from the output tables
under `/root/capsule/scratch/dane/reorg/` (named where used). Line numbers are those of the files on this branch.
"S1" to "S6" are the stage documents, "C" is `docs/dane_consolidation.md`, "R" is `code/dane/README.md`._

## 1. Same quantity, same value

Rows marked "yes" agree or are explained in the text; they are listed so the check is visible.

| Quantity | Doc A (line, value) | Doc B (line, value) | Explained? | Suggested fix |
|---|---|---|---|---|
| Filter: how far the 3 Hz zero-phase filter spreads a response backwards | S1 L188-193: step 10% point 75 ms earlier, transients 31-75 ms earlier, peaks 21-42 ms later | S4 L22-24, S5 L275-277, S6 L28-29: "about 150 ms" backwards; C L158: "about 0.3 s" | **No.** S1 says it states the limits "once", and its numbers do not give 150 ms or 0.3 s | Use one statement, taken from S1's simulation, in all documents. If 150 ms means something else (for example the impulse response's decay side), say so in S1 and cite it |
| Filter: half-rise accuracy | S1 L192: "within 15 ms" (simulated range -15 to +12 ms) | C L190: "within about 10 ms" | No (C is older) | Change C to 15 ms |
| Filter: sampling | S1 L193, S2 L191, S5 L276: 50 ms samples | | yes | none |
| DA-NE zero-lag r, all time | S2 L77: 0.21 (0.209; 127 sessions, 10 mice); C L83: 0.21 | S3 L149: 0.207 (106 sessions, 10 mice) | Partly. The set differs (127 pair sessions vs the 106 with usable ME) but S3 does not say the 0.207 is not S2's 0.209 | One clause in S3 L148-149 |
| NE-ME r, all / outside bouts | S2 L79, L102: 0.53 / 0.46 (9 mice, 111 fits); C L67: 0.53, 0.45 | S2 L143: 0.51 / 0.45 (7 mice, effector set) | yes (effector set, named in S2 L117-121) | none |
| DA-ME and DA-lick r, all time | S2 L78, L80: 0.30, 0.50 (15 mice) | C L67: 0.31, 0.51 (old M-4 sets); S2 L244: old 0.306 | yes (S2 L240-255) | none |
| DA-NE residual after task | S3 L190: 0.008 ± 0.022, p 0.92 ("a null at 10 mice") | S5 L21-24: within-outcome r about 0.1, p .002 to .014, "beyond task and movement" | Different quantities (continuous vs trial response size), see section 3 below, but not reconciled in either document | See contradiction A |
| DA pre-cue RPE slope, unrewarded / rewarded | S4 L73-74: -0.509 / -0.511 (111,805 trials) | S6 L143: -0.509 (same rows, max diff 1e-16); S6 L144, L158: -0.520, rewarded -0.523 (110,461 trials, covariate rows) | yes (S6 L143-144). Checked in `outcome_coding/window_summary.csv` and `precue_state/s5_slope_summary.csv` | none |
| NE and ME pre-cue slopes, unrewarded | S4 L75-76, L59: NE -0.105, ME -0.202 | S6 L143-144: NE -0.105, ME -0.202; on covariate rows NE -0.110, ME -0.205 | yes | none |
| NE pre-cue slope, rewarded | S4 L71: -0.084 | S6 gives no rewarded NE value | n/a | none |
| Post and change slopes, unrewarded (DA / NE / ME) | S4 L73-76: post -0.212 / +0.112 / +0.021; change +0.297 / +0.217 / +0.222 | S6 L170-172: post -0.245 / +0.094 / +0.004; change +0.275 / +0.204 / +0.209 | **Partly.** S6 says covariate cells use 110,461 trials (L143-144) but the section 5(c) table does not say which row set it is on. The shifts (up to 0.033) are larger than the pre-cue shift (0.011) | State the row set under the 5(c) table. If all-row values exist for post and change, use them |
| NE RPE \| rewarded | S4 L71: post 0.291, change 0.375 (0-2 s); L234: late window 0.425 / 0.341 | S4 L111: 0.18-0.26 under every method | yes (windows named) | none |
| ME post-outcome RPE slope | S4 L59: +0.03 / +0.02, n.s.; S4 supp L303-305, C L132, L318 | S6 L172, L205-209: ME post minus tail +0.158 (13/15 sign), change slope "carried by the post level" after tail removal; S4 supp L353-356: ME alone decodes RPE at r about 0.13 | Partly. S4 supp discusses its own gap; S4 L59 and C do not mention S6 | See contradiction B |
| Kernel transfer: NE / DA outcome R², offsets | S3 L250-254: default NE 0.325, +0.07; DA 0.116, +0.44 (clean set: 0.078 / 0.010) | S4 L121-123: NE 0.33, 0.07; DA 0.12, +0.44 | Partly. Values agree, but S4 gives only the default fit set | See contradiction C |
| Lick-free kernel bound | S3 L293-295: NE offset -0.28, DA R² -0.24 | S4 L122-123: the same | yes | none |
| Trial set of stage 4 | S4 L35: 111,805 / 251 / 15; 329,162 rows | S6 L48: 111,805 / 251 / 15; 329,162 rows; L49-50 comparison rows 325,208 = 165,767 + 48,980 + 110,461 | yes | none |
| Pair-rule trial set | S4 L44, L295: 46,398 trials, 104 sessions, 10 mice; 22,342 rewarded | S5 L85-86: 46,398, 104, 10; 22,342 / 24,056 | yes. Side-camera subset 75 sessions, 9 mice, 34,316 (S4 L296) = 16,280 + 18,036 (S5 L87) | none |
| Pair-rule counts 127 sessions, 10 mice | S2 L37, S3 L62, S4 L290, S5 L79 | S2 L186 (transients) | yes, all agree | none |
| Pair-set intermediate counts | S4 supp L290-295: 127 -> 106 (ME) -> kept 47,569 -> poor fit out 104 | S5 L79-85: 127 -> kept 57,173 -> poor fit out 123 -> ME 104 | Same end point. The filter order differs, so the middle rows differ (4 sessions out vs 2) | Minor: one clause saying the order differs |
| Site rule NE counts | S1 L31, S2 L46, S3 L53, S4 L37: 10 NE sites, 106 sessions (105 in S4), 9 mice; 36 of 40 sites kept | S6 L39, L44: 38 of 40 sites, NE 12 sites, 132 sessions, 10 mice | **No.** S6 sections 1-4 apply the site rule without the "usable ME" requirement (815334 PL stays), but S6 does not say so | State it at S6 L39 and in the S6 "Choices" (it is implied at L338-340 only for trial inclusion) |
| ME rows in S6 | S1 L40: ME vs Q_chosen 113,994 trials, 251 sessions | S6 L45: ME 113,991 trials, 258 sessions | Different sets, near-equal numbers by coincidence | none |
| S6 fig1 n vs S6 table n | S6 L47: last-outcome tail rows 192,656 / 60,814 / 110,343 | `fig1_raw.png` titles: 192,534 / 60,776 / 110,254 | No (the figure probably drops the last time bin) | Minor: note it or reconcile |
| Pre-cue DA x log RT r | S6 L119: -0.126 (15/15) | S6 L243: -0.127 (15/15, fip_19 supp) | Not explained (different inclusion) | Minor: one clause |
| ME onset rule | none of S1-S6 states it | code: `ME_ONSET_KW` = z > 2.5 on the z-scored 100 Hz trace, 0.5 s refractory, 30 ms minimum run (`shared/motion_energy.py` L55) | n/a | Add one line to S1 L140 (first use) and to R. S1 3.7 ± 0.5 onsets/min per mouse and S3 L75 72,379 onsets (3.8/min pooled over 18,927 min) agree |
| Lick refractory (40 ms) | S1 L34, L309: 40 ms for FIP sections, not the M-1 ME-only sections; S3 L28, L529: 40 ms, choice lick kept; R L70 | S2: not stated. `shared/coupling.py` L230 and `shared/movement_traces.py` L149 build lick rate from `rec["licks"]` with no refractory call; S3 L529-530 says old M-14 used all lickometer events | **No.** S2's lick-rate correlations (DA-lick 0.50, bouts at 0.7 s gap) appear to use unfiltered events, S3's lick block and the S3 effector table use the filtered ones. S4, S5, S6 do not state the rule (code does) | State it in S2 (filtered or not) and one line in S4, S5, S6 |
| Empty ME bins | S2 L62-63: "no empty ME bins inside the recording" (258 sessions, ME gaps cropped) | S3 L83-84: 2,990 empty bins in `818580_2025-11-17`, filled with the session mean; `encoding_model/missing_samples.csv` confirms | **No.** Both use the same 258 sessions | Check whether those bins lie inside the recording in S2's crop. Reword S2 L62-63 or S3 L83 |
| Median RT 0.16 s | S4 L147, C L138 | none other | yes | none |
| DA tail tau | S6 L73-76: 6.6 s (one exponential), 6.0 s and a long tau median 94 s (IQR 20-128 s) | C L256: "6.6 s plus a ~20 s part"; C L273: 6.6 s | C is older and 20 s is the IQR low end | Update C |
| DA pre-cue level and RT | S6 L129-131: tail takes two thirds, a third left (-0.042, 13/15) | C L257-258: tail "carries pre-cue DA's whole relation to RT" | C is older, contradicts S6 | Update C |
| Stage 5 headline vs C | S5 L21-36: partial r about 0.1; movement shares 0-30 %, none at 0-2 s | C L49-50, L88, L245-248: "three quarters unexplained", "movement removes 20-27 %", residual 0.14 vs 0.09 | C is older | Update C or mark it superseded by S5 |
| Timing of NE vs DA | S1 L202: half-max NE 65 ms before DA 85 ms at the cue | S2 L190-192: NE after DA by 0.09 s in transients; S5 L265: NE peak 0.45 s vs DA 0.40 s | Different events, neither document says so | See contradiction G |

## 2. Same term, same meaning

| Term | Finding |
|---|---|
| Pre-cue level | S4 L14, S6 L20, C L17: mean over -1 to 0 s before the go cue. **S5 L55-56 does not give the window** ("the window before the go cue", the S-4 `baseline_precue`). **S1 L88-90 baselines instructed bouts at -1 to -0.2 s before the go cue**, a different window with a different purpose (it keeps 0.2 s clear of the cue response). S1 never calls it "pre-cue level", but S1 L266-283 uses the S-4 `baseline_precue` (-1 to 0 s) for the "old default" traces. Suggest: S5 states -1 to 0 s; S1 says its bout baseline is a separate 0.2 s-guarded window |
| post, change, post_adj | Consistent in S4 L14-17, S5 L58-62, S6. Implementation differs: S4 enters the pre-cue level as a covariate in the RPE model; S5 regresses each signal's own pre-cue level out of that signal, then correlates. Same idea, not the same estimator. Say so in S5 L60-62 |
| Window names | early 0-0.5, late 0.5-2, full 0-2, Rachel 0.33-1 agree in S4 L13, S5 L54-57, C L275. S1 uses "0-2 s after the event" including the go cue (L61-62). S3 uses "task period" (go cue to outcome + 3 s) and "outcome period" (outcome to + 2 s) in L236, and "task period" for in-trial ME onsets in L75-77 and L413-418. These are not the S4/S5 windows. Add a one-line gloss in S3 L236 |
| "kept" trials | S1 L32, S4 L32, S5 L81: responded, no auto water, not the trial after. **S1 L36 and L325-328 use "kept" for instructed bouts with only the auto-water trial itself dropped** (S1 states this in "Choices"). S6 uses "included" (fip_19 rule: engaged, RT >= 30 ms) in sections 1-4 and stage 4's set in section 5, stated at L338-340. OK, but S1 L36 should not share the word |
| Site rule vs pair rule | S2 L21-39, S3 L46-64, S4 L41, S5 L77-79 agree (site: >= 5 sessions with usable bottom ME; pair: same-side DA and NE, one side per mouse, >= 3 sessions). **S6 L39-44 applies the site rule without the ME requirement** (see table). C L18 describes them loosely (15 DA mice, 9-10 NE mice) |
| ME scale | S1 L17 is the only place that gives the floor (1st percentile). S3 L21, S5 L55, S6 L21 say "floor_sd" or "SDs above the session floor". S4 L146-147 calls it "z (ME floor-SD)". Not wrong, but define once in S1 and point to it. ME onsets use the z-scored trace (not the floor scale); no document says so |
| "mice > 0" | S3, S4, S5 use "mice positive" counts, including "(0/15)" for negative effects. **S6 L119-125 uses "mice negative" (15/15, 13/15) while S6 L158-160 uses mice positive (0/15)** for the same kind of negative effect. Use one convention in S6 |
| "not detected" | S1, S4, S5, S6 write "not detected" with n and "cannot exclude". **S3 L194-195 calls p 0.92 at 10 mice "a null"** and S3 L214-215 "a negative result, kept". Align with S5 L275 and S6 L77-78 wording |
| "share removed" | Only S5 (defined L70-71). S3 uses "covariance shared"; S4 "shares variance with". Consistent in meaning |
| "tail" | S6 L21 defines it (what an earlier outcome adds to the pre-cue level). S4 uses it as defined. **S3 L277 and L283 use "the tail of the outcome response"** loosely (kernel leakage). Not the same thing; use "late part of the outcome response" in S3 |
| 0.7 s lick bouts and "inside / outside" | S2 L17-19 defines inside (bout span +/- 25 ms) and outside (> 0.5 s from a lick). S1 L96, S3 L429 speak of "lick bout outside a trial" / "between trials" without the gap. Fine, but S1 should give the 0.7 s gap once |

## 3. Claims that contradict across stages

**A. Is there DA-NE coupling beyond the task? (S3 vs S5).** S3 L194-195: removing the task leaves the continuous DA-NE r at
0.008, "indistinguishable from zero". S5 L9-13, L21-24: within outcome, response sizes co-vary at r about 0.1 (p .002 to
.014) "beyond task and movement"; "the only test of coupling beyond what the task predicts". S5 L15-17 hands the
continuous residual to stage 3, and C L135 gives the reason (different quantities: continuous residual is mostly
outside responses; the trial measure is inside outcome windows). Neither stage cites it. A reader sees "zero" and
"0.1". Not acknowledged in either: add C L135's reasoning to S5 answer 1 and to S3 section 4.

**B. Where DA's positive RPE slope comes from (S4 vs S6).** S4 L81-83: "'DA codes RPE positively' is only true of
the change from pre-cue" (the whole positive slope is the pre-cue offset). S6 L170-171, L205-207: after removing the held-out
tails from both levels, DA's post slope is +0.172 (13/15) and the change slope +0.201; the baseline accounts for
about a quarter of the change slope. Same for ME: S4 L59 and C L132, L318 say ME post has no RPE slope, S6 L208-209 finds
+0.16 after tail removal. S4 acknowledges S6 only for the pre-cue offset (L165-167). Not acknowledged for the post
level. Add a sentence to S4 section 3 and to the S4 summary table (L373-375).

**C. Is the between-trial kernel result robust? (S3 vs S4).** S3 L270-280 and L332-343: transfer R² depends on the fit
set (DA 0.12 to 0.01 with the clean set) and DA's transfer rests on lead weights (R² -0.09 without them). Offsets
hold in both fit sets. S4 L121-123 gives the default fit-set R² and "DA's outcome response is not a movement
response" with no pointer. The conclusion survives (offset +0.44 to +0.52, 15/15), so this is a missing pointer, not a conflict.

**D. Where the DA-NE covariance lives (S2 vs S3).** S2 L107-109: DA is unrelated to NE and ME outside lick bouts
(r 0.03), so the whole-session DA-NE r is found only in the 13 % of time the mouse licks. S3 L168-175: "ME's share is
real" (ME first 0.183). These fit together (ME's share must sit inside bouts) but S3 does not say so.

**E. Transients (S5 vs S2).** S5 L16-17: "Transients are a separate stage". S2 L186-197 and C L199, L427: transients are a
supporting section of stage 2. Fix S5 L17.

**F. Pre-cue DA as value or recency (S5 vs S6).** S5 L153-155 and L296-297 read DA's pre-cue level (r 0.306 with Q_sum)
as value ("high value raises DA's pre-cue level"). S6 L174-176 and L177-181 show the same dependence is mostly reward
recency in seconds, and say the test cannot separate recency from value. S5 does not cite S6. Add a cross-reference.

**G. NE precedence.** S1 L201-202 (half-max NE 65 ms, DA 85 ms after the cue) has NE first; S2 L190-192 (NE after DA by
0.09 s in transients) and S5 L265 (NE peak 0.45 s, DA 0.40 s) have NE later. Different events, and S2 says it is
not a neural delay, but nobody says the cue-evoked order differs. C L90 says no precedence claim is supported. One
sentence in S2 L190-192 pointing to S1 L202 and to the filter limits closes this.

**H. DA lead before licking (S3 vs S6).** S3 L359-364 lists four readings of the DA pre-lick lead; none is
"reward recency", which S6 L250-251 shows (licks halve DA's 5-10 s tail kernel). Not a conflict; worth a pointer.

## 4. Cross-references

- All `docs/...` paths cited in the six documents exist (checked by script). All PNG names cited exist under
  `docs/dane_results/figures/stageN/`, except **S4 L349-351 `supp_decoding_pooled_r2.png`**, which exists only in
  `/root/capsule/scratch/dane/reorg/outcome_coding/supp/`. Copy it or say "in the output folder".
- S4 L165 "Stage 6 section 5" exists and says what is claimed (tail takes the pre-cue slope from -0.52 to -0.08: S6
  L177-179). S4 L22-24 "relevant to section 5" exists. S4 L349 "section 7 of `docs/dane_consolidation.md`" exists
  (L359-360).
- S5 L9 and L303 "`docs/dane_consolidation.md`, section 6" exist; the quote "may be a by-product of size coupling; not
  yet checked" matches C L302.
- S5 internal references (6e, section 3, section 6) exist. S6 internal references (section 7, section 2) exist.
- S1 L133 "`check_stage1.md` §7" exists (L93 of that file).
- S3 L7 and S2 L6 name feature branches (`remote/dane-c-...`), which will be deleted after merge. Not wrong, but it
  will go stale.
- S3 L412 "stages 4 and 5" and S2 L92 "stage 3" are correct. S1 L83 "stage 4" is correct.
- No document links forward from S1 to S6 or from S5 to S6 (see F above).

## 5. Colours

Checked by reading figures and by counting pixels of `#1f4e9c` (DA) and `#d95f02` (NE) in
`docs/dane_results/figures/stage1..6/`.

- DA blue `#1f4e9c` and NE vermillion `#d95f02` are present, with exact values, in stage 1 (task traces, cue figures,
  movement types, example session), stage 2 (correlation, transients), stage 3 (example, onsets, kernel, sensitivity),
  stage 4 (time courses, supp), stage 5 (`fig_precue.png`) and stage 6 (streaks, kernels, tail figures). No figure
  swaps them.
- Rewarded orange (`#e69f00`) and unrewarded grey are used consistently in stage 1 task traces, stage 4 `fig1_raw`,
  `fig7_licks`, stage 5 (removal, windows, timing, sensitivity) and stage 6 (`fig1_raw`, `fig2_kernels`). ME is
  dark grey in S1 `fig_task_traces.png` and S3 `variance.png`.
- Figures that colour a signal only by panel title (no DA blue or NE vermillion): S3 `variance.png` (task light
  blue, licks green, ME grey, documented in S3 L558-559), S4 `fig3_neural.png`, `fig10_sensitivity.png` and most S4 figures
  (one colour per covariate set, grey/teal/pink/green/purple). S4 L431-432 says "figure colours from
  `shared/style.py` (DA blue, NE vermillion)"; true only for the time-course and supp figures. S3's task events
  (light blue) sit close to DA blue; S4's pink and green covariate colours sit close to S3's licks green. Minor.
- Mouse colours collide with signal colours: S2 `supp_opposite_hemisphere.png` colours the five mice with an
  Okabe-Ito palette that includes blue and vermillion. S1 `fig_filter_timing.png` uses `#0072b2` for the simulation.
  Neither is a signal, but a reader may take them as DA and NE. Minor.
- S1 L318-319 correctly notes that the colours are the reverse of the kinematics repo's FIP notebooks (DA vermillion,
  NE blue); `CLAUDE.md` says the notebook convention. Worth one line in `code/dane/README.md` for people moving
  between the two.

## 6. Presentation readiness

| Stage | Clear answer near the top? | n at every filter | Choices I made | Figures inline |
|---|---|---|---|---|
| 1 | **No.** The top is a signals paragraph and the n table; findings are in sections 2-8 | yes (L23-46) | yes (L294) | **none** |
| 2 | **No.** "What this stage asks" then inputs; the result bullets are in section 2 (L86-93) | yes (L27-64) | yes (L262) | **none** |
| 3 | **No.** The answers are bold bullets in sections 2-3 (L124-128, L168-172) | yes (L42-91) | yes (L517) | **none** |
| 4 | **No.** The per-signal answer table is at L367, near the end | yes (L26-46, plus supp L287) | yes (L416) | one (supp only) |
| 5 | **Yes** ("Answer in brief", L19-47) | yes (L73-94) | yes (L413) | all |
| 6 | **No.** The answer per signal is inside section 5 (L174-198) and L200; the question paragraph (L14-17) has no answer | yes (L33-54) | yes (L318) | all |

Suggested: a four-line "Answer in brief" for S1 to S4 and S6, copied from the existing bold bullets and the S4 L367
table, and embedding the primary figure of each section as S5 and S6 do. Each document otherwise has the "alternative
explanation" line per result.

## Findings (sorted)

### Should fix

1. **Filter spread: three different numbers.** S1 L188-193 (31-75 ms, peaks 21-42 ms late) vs S4 L22-24, S5 L275-277,
   S6 L28-29 (about 150 ms) vs C L158 (about 0.3 s). S1 is meant to be the one place. Pick one and cite it.
2. **S4 section 3 (L81-83) and summary table (L373-375) vs S6 section 5(c) (L170-171, L205-209).** DA's post slope is
   positive after tails are removed (+0.172, 13/15); ME post is +0.16 after tail removal. S4 says the positive DA slope
   is only the pre-cue change, and that ME has no post slope. Add the S6 result to S4.
3. **S3 section 4 (L194-195) vs S5 answer 1 (L21-24).** "Zero beyond the task" and "0.1 beyond the task" need the
   reconciling sentence in C L135 in both documents.
4. **S6 L39-44 site rule differs from S1-S4** (38 of 40 sites, 12 NE sites, 132 NE sessions, 10 NE mice vs 36 of 40, 10, 106,
   9). State that S6 sections 1-4 do not require usable ME.
5. **S2 L62-63 vs S3 L83-84.** "No empty ME bins" vs 2,990 empty bins in `818580_2025-11-17` in the same 258 sessions.
6. **Lick refractory.** Not stated in S2 (its lick rate seems unfiltered, against R L70 and S1, S3), nor in S4, S5, S6.
   State it in each, and say what S2's lick-rate numbers use.
7. **ME onset rule appears in no document** (S1 L140, S3 L75, L413 use it). Add `ME_ONSET_KW` (z > 2.5, 0.5 s refractory,
   30 ms) once.
8. **S5 L17 "Transients are a separate stage"** contradicts S2 section 6 and C L199.
9. **Answers at the top:** missing in S1, S2, S3, S4, S6 (only S5 has one). Figures are not inline in S1-S3.
10. **S6 section 5(c) table (L168-172)** does not name its row set; values differ from S4 section 3 by up to 0.033.
11. **C is stale on S5 and S6**: C L49-50, L88, L245-248 (three quarters unexplained, 20-27 %), L256-258 (tail "carries
    pre-cue DA's whole relation to RT", "20 s part"). Update or mark superseded before it is shown.

### Minor

- S4 L121-123: add a pointer to S3 sections 5-6 (fit-set and lead dependence of the transfer R²).
- S3 L148-149: say 0.207 is the 106-session value (S2 gives 0.209 on 127).
- S3 L168-175 and S2 L107-109: say the ME share of DA-NE covariance sits inside lick bouts.
- S5 L153-155, L296-297: cross-reference S6 (DA pre-cue level is mostly reward recency).
- S2 L190-192 and S1 L202: one sentence on the cue-evoked vs transient order of NE and DA.
- S3 L359-364: add reward recency (S6) to the readings of the DA pre-lick lead.
- S5 L55-56: give the pre-cue window (-1 to 0 s). S1 L88-90: name the -1 to -0.2 s bout baseline as separate.
- S5 L60-62: note post_adj is residualising in S5 and a covariate in S4.
- S1 L36 vs L32: "kept" has two rules; rename the bout one.
- S3 L236 and L75-77: gloss "task period" and "outcome period" (not S4/S5 windows). S3 L277, L283: "tail" used loosely.
- S3 L194-195, L214-215: "a null" at 10 mice vs "not detected" elsewhere.
- S6 L119-125 vs L158-160: one "mice positive" convention.
- S6 L47 vs `fig1_raw.png` n; S6 L119 (-0.126) vs L243 (-0.127).
- S4 L349-351: copy `supp_decoding_pooled_r2.png` to `docs/dane_results/figures/stage4/`.
- S5 L79-85 vs S4 L290-295: the pair-set filter steps run in different orders (same end point).
- ME scale defined only in S1 L17.
- Colours: S4 L431-432 claim wider than the figures; mouse palette in S2 `supp_opposite_hemisphere.png` and S1
  `fig_filter_timing.png` reuse blue and vermillion; one README line on the notebook-vs-`dane` colour reversal.
