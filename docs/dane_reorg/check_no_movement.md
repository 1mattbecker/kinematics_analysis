# Check: A-2 "ITI: no movement" control events (stage 1), branch `remote/dane-r-no-movement` @ 034f463

Independent check, 2026-12-16. My scripts and tables: `/root/capsule/scratch/dane/r_check_no_movement/` (own code for
checks 1–6; only `load_fip` / `select_sites` / `apply_refractory` of the builder's module were used to read the
258 sessions, and `shared/` for ME onsets and `label_context`). Builder's code and outputs not touched.

| # | Check | Verdict |
|---|---|---|
| 1 | Definition holds for every stored control | PASS |
| 2 | Match quality | PASS on the matched variables; CONCERN on unmatched ones (last outcome type, NE/ME pre-level, recent licks/onsets) |
| 3 | Recomputed responses and differences | PASS (identical to 4 decimals, all 21 DA/NE/ME rows) |
| 4 | "No movement" is stillness | CONCERN (a trough, not floor; 14 % of windows hold high ME without an onset) |
| 5 | Selection artefact / default window | CONCERN (mechanism is on the before side; conclusions depend on the window) |
| 6 | DA baseline trend | PASS, explained: early-ITI recovery |
| 7 | Stored-output equivalence | PASS |
| 8 | Document vs tables, code rules | PASS with wording changes |

## 1. Definition (own code, all 256 sessions with targets, 18,312 controls; includes every mouse and NE session, so the 15 seeded sessions are a subset)

Brute-force checks from raw `rec["licks"]` (after the 40 ms refractory filter) and `rec["me_onsets"]` (all onsets), no
`searchsorted` shortcuts:

| Violation | Count |
|---|---|
| lick in −1..+1 s | 0 (closest lick 1.00003 s) |
| ME onset in −1..+1 s | 0 |
| ≤ 2 s after the preceding go cue | 0 |
| no later go cue | 0 |
| within 1.5 s after an outcome or an ignored go cue (not "quiet") | 0 |
| two controls closer than 2 s | 0 (minimum gap 2.0 s) |
| duplicates | 0 |
| coinciding with a target | 0 |
| outside first cue .. last cue + 10 s | 0 |

## 2. Match quality (matched pairs, n = 18,312 each)

Matched variables: balanced. Time since last outcome quartiles 3.30 / 4.70 / 7.46 (targets) vs 3.30 / 4.70 / 7.45 s
(controls), KS 0.006, p 0.87; time in session 1166.6 / 2366.3 / 3463.4 vs 1166.5 / 2368.9 / 3465.8 s, KS 0.003. Per
session: 0 of 244 (since outcome) and 0 of 245 (time) sessions have KS p < 0.05 (minimum p 0.98 and 0.34). 99 targets
and 99 controls have no previous outcome.

Not matched (targets vs controls):

| Variable | Targets | Controls | Note |
|---|---|---|---|
| last finished trial: rewarded / unrewarded / no response | 41.5 / 47.4 / 11.1 % | 30.7 / 58.2 / 11.0 % | chi2 498, p 7e-109; per-mouse mean rewarded share 0.425 vs 0.302. **Imbalance** |
| time to next go cue, median | 3.65 s | 3.58 s | KS 0.017, p 0.012; negligible |
| trial number, quartiles | 132 / 259 / 386 | 132 / 259 / 385 | KS 0.002 |
| time since last go cue, median | 4.66 s | 4.68 s | KS 0.028; negligible |
| time since last lick, median | 2.97 s | 3.38 s | KS 0.089, p 1e-63. Targets are closer to earlier licking |
| time since previous ME onset, median | 5.37 s | 6.57 s | KS 0.086. Controls cannot be preceded by an onset < 1 s, targets can |
| pre-event DA (−2..−1 s), mouse level | −0.148 | −0.204 | diff +0.055, 10/15, p 0.33 (no imbalance) |
| pre-event NE (−2..−1 s) | +0.304 | +0.028 | diff +0.277, 9/9, p 0.004. **Imbalance** |
| pre-event ME (−2..−1 s) | 1.575 | 1.108 | diff +0.468, 15/15, p 6e-5. **Imbalance** |

The outcome-type imbalance does not carry the result: the builder's "exact last outcome type" variant gives control DA
+0.064 and event − control +0.028 (p 0.073), against +0.053 and +0.039. The NE/ME pre-level difference is the movement
building up before an onset (and the trough the controls sit in, check 4); it enters the NE/ME event − control
differences as part of the "response" (baseline −1..−0.2 s is lower at controls than before targets).
Lick bouts (median 6.1 s since outcome) and ME onsets with licking (5.5 s) are not matched by these controls (4.7 s);
the own-matched variant (builder, variant 3) shows the same numbers (DA lick bout − control −0.078, p 0.048).

## 3. Recomputation (own code; session -> site -> mouse, Wilcoxon over mice)

All rows equal the builder's `context_numbers` to 1e-16 (mean) and in p (animals unit); examples DA / NE / ME:
control +0.053 (14/15, p 0.0012) / −0.083 (2/9, 0.039) / −0.101 (2/15, 0.002); lick bout − control −0.075 (3/15,
0.018) / +0.524 (9/9, 0.004) / +0.613; ME onset with licking − control −0.100 (4/15, 0.064) / +0.642 / +1.030; ME
onset without licking − control +0.039 (12/15, 0.083) / +0.477 / +0.560. Counts: 18,417 targets, 18,312 matched,
251 sessions with ≥ 3 controls (and ≥ 3 targets).

## 4. Is the control still?

ME (floor scale) at the control: mean −1..+1 s sits at the 55th percentile of the session's ME samples (IQR 42–64; 62.5 %
of control windows above the session median, 0.7 % above the 90th percentile; per-mouse median 48–61). Targets: 72nd
(window mean), 97th (at t). So the control is not at the floor, it is average ME with a trough around t:

| ME mean in 0.5 s bins, lag −3 … +3 | −3 | −2 | −1.5 | −1 | −0.5 | 0 | +0.5 | +1 | +1.5 | +3 |
|---|---|---|---|---|---|---|---|---|---|---|
| control | 1.21 | 1.16 | 1.06 | 0.91 | 0.77 | 0.74 | 0.77 | 0.99 | 1.04 | 1.12 |
| NE at control | 0.09 | 0.06 | −0.01 | −0.09 | −0.21 | −0.22 | −0.21 | −0.08 | 0.02 | 0.05 |

Any 20 Hz ME sample above session mean + 2.5 (an approximation of the 2.5 SD onset rule, 20 Hz not 100 Hz): 14.1 % of
control windows (89 % of target windows) without an ME onset; 27.7 % when an ME onset lies in −3..−1 s, 9.5 % when not;
half of the high windows follow an onset at −3..−1 s. So part of the control windows holds the tail of a movement (a
long movement or one the onset rule did not split by its 0.5 s refractory) or ME elevated without a crossing; no
paw keypoints were used to test grooming. Other routes, not tested: slow drift of the ME floor (the percentile
is within-session, and spread across mice is small).

## 5. Selection artefact and the window

Post-hoc subsets of the default pairs (no re-matching; mouse level; control response / event − control for ME onsets
without licking):

| Extra exclusion | Controls kept | control DA | control NE | control ME | diff DA | diff NE | diff ME |
|---|---|---|---|---|---|---|---|
| none (default −1..+1) | 18,304 | +0.053 | −0.083 | −0.101 | +0.039 | +0.476 | +0.560 |
| also −2..−1 | 12,169 | +0.028 | **+0.053** | **+0.055** | +0.050 | +0.368 | +0.460 |
| also +1..+3 | 9,097 | +0.054 | **−0.134** | **−0.173** | +0.056 | +0.495 | +0.601 |
| also +1..+2 | 12,476 | +0.055 | −0.119 | −0.151 | +0.044 | +0.487 | +0.589 |
| also −2..−1 and +1..+3 | 5,800 | +0.032 | +0.037 | +0.028 | +0.066 | +0.350 | +0.466 |

Builder's re-matched −2..+3 variant: control ME −0.010 (8/15), NE +0.002, DA +0.034; 16,415 of 18,417 matched.

The builder's statement (recovery after +1 s) is the wrong half. The ME/NE dip comes from the **before** side: controls
with an onset or lick in −2..−1 s are in the decay after that movement (ME 1.2 at −3 s falling to 0.74). Removing them
turns the dip into a rise. Removing the after side (+1..+3 s) makes the dip larger (−0.17), because it removes the
controls where ME rises again inside 0..1 s. Both sides must be excluded for the response to be flat.

Recommendation: default exclusion **−2 to +3 s** (the displayed span, the same window as the traces in `fig_movement_contexts`),
with −1..+1 s as the sensitivity row. The baseline then shows "nothing happens" for ME and NE (−0.010, +0.002) and not a
trough. It changes the reading of DA: the event − control differences become DA ME onset without licking +0.056 (13/15,
p 0.015, was +0.039, p 0.083), DA lick bout −0.055 (5/15, p 0.055, was −0.075, p 0.018), DA ME onset with licking −0.082
(p 0.073, was −0.100, p 0.064). NE (+0.39 … +0.56, 9/9, p 0.004) and ME conclusions do not change. Cost: 2,002 of
18,417 targets (11 %) unmatched, 204 sessions with some unmatched; who they are was not checked.

## 6. DA control response (default controls, 15 mice, DA = latNAcc; cell = last finished trial × tercile of time since outcome)

Terciles of time since the last outcome: 1.5–3.8 / 3.8–6.1 / 6.1–641 s. Mean response (post 0..1 minus −1..−0.2 s);
n controls; sign test via Wilcoxon over mice:

| last trial | tercile 1 (1.5–3.8 s) | tercile 2 (3.8–6.1 s) | tercile 3 (> 6.1 s) |
|---|---|---|---|
| rewarded | +0.108 (n 2,508, p 0.03) | −0.017 (3,616, p 0.25) | −0.024 (2,588, p 0.07) |
| unrewarded | +0.114 (6,492, p 0.0003) | +0.017 (5,697, p 0.39) | +0.019 (3,676, p 0.42) |
| no response | — | — | +0.052 (3,251, p 0.015) |

(No previous outcome, 99 controls: +0.23, 7 mice; shown for completeness.) Baseline level (−1..−0.2 s) is −0.44 / −0.27 /
−0.32 after unrewarded trials, −0.07 / +0.12 / −0.16 after rewarded and −0.36 after no response. The rise is the early
recovery 1.5–3.8 s after an outcome (about +0.11 for both outcomes: recovery from the omission dip after unrewarded,
from the post-reward undershoot after rewarded), and it is gone later. It is not a decay of the reward response (the
rewarded late cell does not rise: −0.024) and not a late omission recovery. Because unrewarded trials are 58 % of
controls (47 % of the targets' pool), the pooled +0.05 weights the early cell. Event − control by cell
(ME onset without licking): +0.007 / +0.036 / +0.032 (rewarded), +0.054 / +0.053 (p 0.008) / −0.029 (unrewarded), +0.065
(no response, p 0.01): the +0.039 pooled difference is spread, significant in 2 of 7 cells.

## 7. Stored-output equivalence

All 30 shared parquet tables of `reorg/signals_overview/` against the builder's, after removing rows that mention "no
movement" (context_numbers 32, context_timing 18,312, context_traces 9,292, context_values 4,448, counts 44, headline
32, sections 1): same columns, same rows, max |difference| 0.0, 0 NaN or string mismatches. Eight new tables
(`context_me_level*`, `context_nomove_*`, `nomove_sens_*`) have no old counterpart. No file under `reorg/` is newer than
the builder's run.

## 8. Document and code

Spot-checked over 40 numbers of section 3c against the tables, all agree: step counts (11,353,577 / 5,410,613 / 5,050,824 /
18,417 / 18,312, 99 before any outcome, 258/256/251 sessions, 57 sessions and 14 mice with 105 unmatched), match distance (median 0.016, max
0.199; minimum distance of unmatched 0.2018), quartiles 3.3 / 4.7 / 7.5 s, time-in-session medians 2,366 / 2,369 s,
ME around controls 0.79 ± 0.05 / session 1.04 ± 0.03 / lick bout 1.30 / onset without licking 1.89 / with licking 2.62,
all 21 DA/NE/ME rows of the response table, and the "+0.08 each" NE increase. Sensitivity-section counts were not recomputed (only the
builder's default row, difference 0.0, was read).

Code rules: imports only `shared/*` and external libraries (added: `zlib`); choices in `Settings` (`nomove_*`, seed,
variants); seeded (`default_rng([seed, crc32(session)])`); nothing writes under `reorg/` (default `OUT_DIR` is the old
one, but the builder passed `r_no_movement`). n before and after each filter present (steps table, section 3c).
Alternative explanation present. Hard-coded: the 1e-3 s floor in the log (not an analytic choice), "last finished trial
of an ignored trial = its go cue" (documented only in the sensitivity text).

## Required fixes

1. Section 3c "Else" and the dip explanation: replace "rises again after +1 s" as the cause by "ME and NE fall from the
   decay of an earlier movement (an onset or lick in −2..−1 s); excluding −2..−1 s removes the dip, excluding +1..+3 s
   deepens it".
2. Make the default decision (below) before the numbers in the Raw observations are used elsewhere: the DA statements
   "lick bout becomes a dip (p 0.02)" and "ME onset without licking no longer significant (p 0.08)" depend on the
   window (−2..+3 s: p 0.055 and +0.056, p 0.015).
3. Report the last-outcome-type imbalance (41.5 % vs 30.7 % rewarded) and the NE/ME pre-level imbalance in the match
   quality paragraph; say that lick bouts and ME onsets with licking are compared with controls matched to the
   ME onsets without licking (medians 6.1 and 5.5 vs 4.7 s).
4. Say that 14 % of the default control windows hold a high-ME stretch without an onset (half after an onset at
   −3..−1 s), so "no movement" means "no ME onset and no lick", not stillness.

## Wording changes

- "no movement" label: "no onset or lick" (or "quiet ITI control").
- "(Matt's specification)" for the default: add "−2 to +3 s preferred (this check), −1 to +1 s as sensitivity".
- DA "rises slowly (+0.05 z)": add "in the first 4 s after an outcome (+0.11); flat later".

## Recommendation

Default exclusion window −2 to +3 s; keep −1 to +1 s as the first sensitivity row. Both are stated beside each other
in the document, because the DA lick-bout and ME-onset-without-licking differences cross p 0.05 between them.

## Not verified

Grooming (no paw keypoints used); ME onset threshold in check 4 approximated at 20 Hz; the re-matched −2..+3 s
variant's pairs are not stored, so its match quality and the unmatched targets' profile (check 5) are not checked;
checks 5/6 use post-hoc subsets without re-matching.
