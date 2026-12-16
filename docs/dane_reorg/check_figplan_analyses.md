# Check of the figure-plan analyses moved into stages 4 and 6 (switch against stay, laterality, lick rate)

Checker, 2026-12-17, on `remote/dane-r-figplan-analyses` (head c3b764d). Own code in `docs/dane_reorg/check_figplan_code/`
(`common.py` = switch from the session records' choices, per site x session OLS, session -> site -> mouse, Wilcoxon;
inputs: stored `reorg/precue_state/s5_rows.parquet`, M-9 records; nothing of the builder's section functions). Outputs in
`/root/capsule/scratch/dane/r_check_figplan/` (`d.parquet` = the switch rows). Nothing under `reorg/` or the builder's folders was written.

| # | Verdict |
|---|---|
| 1 | PASS (every S1 number reproduces to the third decimal); CONCERN: S1 is not reported with the window's licks, which take 60 % of it |
| 2 | CONCERN: the deficit is not a pure Q artefact, but it is one first trial, a third as large when the new side was visited 1-2 trials ago, and smaller when matched; word it "relative to the model's RPE" |
| 3 | PASS numbers; FAIL for one sentence of the stage 4 text (the tail alone does not remove the rewarded slope) |
| 4 | S3 DA PASS; **S3 NE FAIL** (the pre-cue switch term does not survive pre-cue ME); S4 PASS |
| 5 | PASS numbers; CONCERN: "+0.35 in one-site mice" cannot be told from a mouse's spout preference; in both-sided mice the spout term is 4x larger than the contra term |
| 6 | PASS |
| 7 | PASS with three wording fixes |

## 1. S1 on all mice (own code)

DA latNAcc, 0-2 s, per site x session OLS: `1 + reward + RPE x reward + RPE x (1-reward) + trial_frac` + terms; switch = choice
differs from the previous responded trial's; cells with >= 5 switches and >= 2 per outcome; >= 50 rows. n: DA with a switch value
167,402 site-trials / 251 sessions / 15 mice -> switch cells 155,314 / 230 sessions / 349 fits (NE 45,784 / 96 / 100 fits).
Same counts as `switch_counts.csv`.

| switch x reward, `post` | own | builder |
|---|---|---|
| switch + switch x reward | -0.243 (0/15, p 6e-5) | -0.24 (0/15) |
| + previous outcome | -0.200 (1/15, p 2e-4) | -0.20 (1/15) |
| + held-out tail (`tail_cue`) | -0.181 (2/15, p 3e-4) | -0.18 (2/15) |
| + both | -0.175 (2/15, p 3e-4) | -0.17 (2/15, p 3e-4) |
| `change` (response - pre-cue), same four | -0.234 / -0.238 / -0.259 / -0.249 (0-1/15) | -0.23 / -0.24 / -0.26 / -0.25 |

Also reproduced: DA rewarded slope `post` -0.506 (none), -0.348 (switch), `change` +0.006 -> +0.226 (12/15, p 0.04); NE switch x reward +0.030
(4/9, n.s.). NE and DA mice both reproduce with the builder's `switch_outcome_summary.csv` and `switch_control_summary.csv` to 3 decimals.

CONCERN (1b, `c1b.py`): the stage's own "+ movement" set (window ME, pre-cue ME, window licks) is only reported for the RPE slopes.
For switch x reward it is: licks alone -0.095 (4/15, p 0.004), ME and pre-cue ME hardly (-0.229, -0.241), all three -0.093 (4/15, p 0.026);
with movement and the tail `post` -0.036 (5/15, p 0.33), `change` -0.114 (3/15, p 0.007). Rewarded switch trials have fewer licks in
0-2 s (9.1 against 9.9), and DA's response rises with licks (+0.12 per lick, 15/15). So "the deficit survives the previous outcome and
the tail" holds, but about 60 % of it goes with the window's licks, and with licks + tail it is not detected in `post`.

## 2. Is S1 a mis-specified value? (own code, `c2.py`)

Rewarded trials of the switch cells, DA, 0-2 s. Q_chosen on rewarded switch trials is 0.07 against 0.50 on stays (raw response difference -0.40 `post`, -0.23 `change`, 0/15).

(a) Matched within site x session on Q_chosen bins (edges 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5), ATT of switch minus stay: 11,523 of 12,267
rewarded switch trials matched; `post` -0.163 (3/15, p 0.007), `change` -0.196 (1/15, p 0.002). Also matched on the previous outcome (9,312 matched):
-0.142 (4/15, p 0.03) / -0.159 (1/15, p 0.004). The deficit stays but is a third to a half smaller than the regression's -0.24, and with 3-4 of 15 mice positive.
Within Q < 0.15 the switch trials still sit lower (Q 0.02 against 0.08), so the matching is not perfect.

(b) Trials since the switch (run 1 = first trial on the new side; reference run >= 4), rewarded x run terms in the same model:
run 1 -0.223 (1/15, p 3e-4); run 2 +0.074 (10/15, n.s.); run 3 +0.035 (7/15). Mean Q on rewarded trials 0.07 / 0.31 / 0.36 / 0.54 for run 1 / 2 / 3 / >= 4.
Restricted to rewarded trials with Q < 0.3 (run 2 mean Q 0.15, run >= 4 0.17, i.e. matched): run 2 +0.035 (8/15), run 3 -0.054 (5/15). So the deficit is the first
trial only, not a lasting state of the new side, and it is gone on the second trial where Q is still low. This is what a switch effect predicts, but also
what a mis-estimated Q predicts if the model's Q corrects after one outcome; (b) alone does not separate them.

(c) Switch to a side left 1 trial ago (A-B-A; 2,588 rewarded; mean Q 0.18) or 2 trials ago (A-B-B-A; 1,425; Q 0.11) against a side not visited in the last two
(8,254; Q 0.035): switch x reward -0.093 (3/15, p 0.005), -0.073 (3/15, p 0.015) against -0.274 (0/15, p 6e-5). Pooled back vs other: -0.081 (5/15) vs -0.274 (0/15). Where Q is
better estimated the deficit is about a third of the size (but Q is still low, 0.11-0.18).

**Answer.** "DA's 0-2 s reward response is smaller on switch trials at equal RPE" does not stand as worded. It stands as: relative to the model's RPE, DA's reward
response on the first trial after a switch is smaller (-0.24 in the regression, -0.14 to -0.16 when matched on Q_chosen and the previous outcome, about a third of that
on switches back to a recently visited side, 60 % of it carried by fewer licks), absent from the second trial on. The data cannot say how much is a smaller response and how much is
the model's Q being wrong on the new side (the builder's own alternative); (a) and (c) say at least some of it is the model. Suggested sentence: "Relative to the model's RPE, DA's response to a
reward is smaller on switch trials (-0.24; -0.14 to -0.16 matched on Q_chosen and the previous outcome; one trial only; partly licks); a smaller response and a wrong Q for the new side are not separable here."

## 3. S2 and the gain table (own code, `c3.py`)

Rewarded RPE slope of DA, 0-2 s, all 380 DA fits (251 sessions) and the 349 switch cells give the same pattern:

| covariates | `post` (switch cells / all DA rows) | `change` |
|---|---|---|
| none | -0.506 (2/15) / -0.510 | +0.006 (8/15) / 0.000 |
| tail only | **-0.194 (5/15, p 0.022)** / -0.202 (4/15, p 0.018) | -0.112 (6/15) |
| switch + switch x reward | -0.348 (5/15, p 0.01) | +0.226 (12/15, p 0.04) |
| switch + switch x reward + tail | **+0.006 (9/15, p 0.56)** / +0.002 | +0.118 (9/15, p 0.15) |
| switch (no x reward) + tail | -0.030 (7/15) | +0.070 (8/15) |

Stage 4's gain table (-0.198, 5/15, p 0.018) is the tail-only model: reproduced (-0.202 on all DA rows). It is not in contradiction with +0.01: they are different models,
and the rewarded slope reaches zero only with both the tail and the switch terms; each alone leaves -0.2 / -0.35. The two covariates are collinear within rewarded trials (RPE = 1 - Q_chosen exactly;
r(switch, RPE) = 0.55, r(tail, RPE) = -0.52, r(switch, tail) = -0.25), so the +0.01 is a statement about the pair.

FAIL (wording): `stage4_outcome_coding.md`, part 1 "Side result": "the negative `post` slope on rewarded trials is the tail of earlier rewards, as on unrewarded trials". The tail alone leaves -0.19 (5/15, p 0.02); the
text of the section "omission floor" (line 132) itself reports -0.198. Sentence for the documents: "The rewarded `post` slope is -0.51 without covariates, -0.20 (5/15, p 0.02) with the held-out tail as a
covariate, -0.35 with the switch terms, and +0.01 (9/15, n.s.) only with both; in the `change` convention +0.01, -0.11, +0.23 (12/15), +0.12 (9/15, n.s.). The earlier statement that DA has no
positive rewarded slope therefore holds with the tail alone and fails only with a switch term, and with tail + switch it is no longer positive."

## 4. S3 and S4

**S3 DA** (`c4.py`, s5_ok rows with the pre-cue level, Q, tail; DA 153,801 site-trials / 230 sessions, NE 45,342 / 96): switch term +0.093 (15/15) -> +0.020 (13/15, p 0.01) with the tail (builder +0.093 / +0.020);
with previous outcome +0.069 (14/15). With pre-cue ME added: +0.093 (no tail), +0.023 (14/15, p 0.007) with the tail: PASS. NE: +0.082 (8/9), +0.075 (8/9, p 0.012) with the tail, +0.072 with the previous outcome: reproduces.

**S3 NE FAIL.** Adding the pre-cue ME (`me_pre`, window -> cue, floor-SD scale; all rows finite) to NE's pre-cue model: switch term +0.082 -> **-0.029 (1/9, p 0.04)**; with the tail and ME **-0.031 (1/9, p 0.03)**.
Pre-cue ME is the dominant term in NE (coefficient +0.77 to +0.81, 9/9; trial-level r(pre, ME) 0.62 against 0.03 in DA). Robust to the form of ME: clipped at the 99th percentile -0.027 (1/9); log -0.030 (1/9); within-session rank -0.013 (4/9, p 0.25); binary ME > 0.5 +0.016 (5/9, p 0.36). Switch trials
do not have more pre-cue ME (0.66 against 0.63), so this is not a simple confound, but NE's pre-cue switch term is not distinguishable from its pre-cue movement dependence. The NE Q slope
does the same (+0.07 -> -0.08, 2/9; outside this check's claims, but worth a line in T8). The document says "it is not the previous outcome or the tail" (true) and lists ME as not done; it must now say it was done and the term goes.

**S4** (per mouse logistic, next responded trial's switch ~ Q_chosen + R1 + R2 + trial fraction + response z within site x session, split by outcome, mice with >= 15 next switches; one row per mouse x trial):
DA after reward -0.464 (1/15 positive, p 1e-4; builder -0.46, 0/15), after no reward -0.253 (3/15, p 0.01; builder -0.25 same); with movement (window ME, pre-cue ME, licks) -0.29 (4/15, p 0.01) and -0.34 (1/15). NE after no reward +0.204 (9/9, p 0.004; builder +0.20, 9/9);
+0.147 (8/9, p 0.03) with movement; NE after reward -0.03 (4/9). The sign count after reward differs by one mouse (own site-averaging of the response), not the conclusion. The split by outcome is already in the model; pooled over outcomes DA is -0.51 (0/15) and
with outcome as a covariate -0.38 (0/15), so the direction is not "reward -> stay". PASS.

## 5. L1 (own code, `c5.py`, `c5b.py`)

DA, s5_ok rows with a left/right choice: 165,767 site-trials, 251 sessions, 24 sites, 15 mice; 9 mice with both sides (129 sessions with both), 6 one-site mice (4 left, 2 right). Left-right correlation across 129 sessions: trace 0.93, pre-cue 0.90, response 0.955,
change 0.948 (builder 0.93 / 0.90 / 0.955 / 0.948). Left - right slope: Q -0.042 (5/9), RPE rewarded +0.068 (5/9), unrewarded +0.031; p 0.36-0.65 (builder -0.04 p 0.57, +0.06 p 0.43; my gate of 20 rewarded/unrewarded trials differs slightly). Contra - ipsi 0.5-2 s after reward:
all +0.174 (11/15, p 0.018), both-sided +0.058 (6/9, p 0.13), one-site +0.348 (5/6, p 0.094): reproduced. Uncorrected over 3 windows x 2 outcomes x subsets (the doc says "one nominal difference among 11 measures").

Spout against contra (late reward response, right - left spout): in the both-sided mice the same quantity is measured at both sites. A contra effect has opposite sign at the left and right site, a spout preference the same sign.
Across the 9 mice the right-left difference at the left site and at the right site correlate +0.91 (same sign in 7/9; contra would give -1). Per mouse: spout term (mean of the two sites) SD 0.41 (range -0.62 to +0.86), contra term +0.058 (SD 0.09, 6/9 positive).
So mouse-specific spout preference is about 4x the contra effect, and its sign varies. In the 6 one-site mice contra - ipsi is +/-(right - left), so +0.35 has an SE of about 0.41/sqrt(6) = 0.17 under a pure spout preference. The pattern in the
one-site mice is not a global right-spout bias (left-site mice +0.37, 3/4 with right > left; right-site mice +0.31 contra, i.e. left > right in both), which is mildly in favour of contra, but with 6 mice and a spread of 0.4 between mice it cannot be separated. Wording below.

## 6. Lick rate

Single rule: `Settings.lick_smooth = 0` (stage 4) and `lick_smooth_samples = 0` (stage 6), both applied in `_lick_rate_smoothed` / `_lick_series` on `mk.lick_rate` (50 ms bins); `LEGACY_LICK_SMOOTH` (10 samples) in both; `LEGACY_WIP` keeps the old value. No other lick-rate smoothing in stages 4 and 6 (`outcome_coding.py` uses the unsmoothed `mk.lick_rate`).
My comparison of all CSV/parquet tables of the builder's runs with `reorg/`: stage 4 supp 63 shared files, 60 identical (max diff <= 1e-9, same NaN pattern, same strings), 3 differ and only in their `lick rate` rows (p6c_summary 54 of 108 rows, p6c_tests 2 of 4, p6c_traces 4,763 of 10,908); 11 new `switch_*` files; nothing missing.
Stage 6 supp tail 43 shared files, 40 identical, 3 differ only in `lick` rows (t5_bins 4 of 16, t5_survivor 4 of 16, t5_traces 9,910 of 39,556); 15 new (t5_p4b_*, t8_*, t9_*); nothing missing. 6c contrast, lick rate, rewarded 5 minus 3: -0.4500 (0/9, p 0.0039); unrewarded 2 minus 0: -0.2465 (1/9, p 0.0078); the ME rows are unchanged (+0.030, 7/9; +0.007, 5/9). PASS.

## 7. Document against tables, n, alternatives, code rules

Spot-checked numbers (document = table = own code unless stated): stage 4 switch x reward -0.24 / -0.20 / -0.18 / -0.17; rewarded slope -0.51 -> -0.35, change 0.01 -> 0.23 (12/15, p 0.04); tail covariate +0.01 (9/15); DA switch term 0.093 / 0.020, NE 0.082 / 0.075 (T8);
NE next switch +0.20 (9/9); DA next switch -0.46 / -0.25 (own -0.464 / -0.253); T9 left-right r 0.93 / 0.90 / 0.96 / 0.95; Q slope -0.04, RPE rewarded +0.06; contra - ipsi +0.17 / +0.35 / +0.06; 129 sessions with both sides, 9 of 15 mice; NE 8 of 9 mice one site, 9 of 10 sites left (confirmed from site names);
counts DA 111,805 / 167,780 -> 111,555 / 167,402 -> 103,381 / 155,314 (230 sessions) -> 102,370 / 153,801; NE 47,233 / 49,577 -> 47,128 / 49,467 -> 43,950 / 45,784 (96) -> 43,520 / 45,342 (all reproduced from the stored rows); raw: switch rate 9.4 % (DA mice, own 0.0941), NE 8.0 %, after reward 6.6 % / no reward 12.0 % (own 0.0659 / 0.1202),
Q 0.07 against 0.42, response after a reward 0.81 against 1.20 (own 0.805 / 1.198), NE 0.84 / 0.66, r(switch, RPE | rewarded) 0.53; lick numbers 4.84 / 4.80 / 0.84 / 1.05. n before and after each filter is stated for every part (stage 4 counts, T8, T9).

Raw descriptives: capsule values confirmed by my own count of the 111,555 trials: 9.10 % switch, 6.09 % after a reward, 11.80 % after no reward, Q_chosen 0.071 on switch and 0.431 on stay trials (switch_raw `all` row: 9.1, 6.1, 11.8, 0.071, 0.43). Stage 4's text carries per-mouse DA means (9.4 %, 6.6 / 12.0 %, 0.07 / 0.42) and `dane_movement_plan.md` I-9 carries the pooled ones.
`figure_plan_draft.md` section 15 carries the capsule values only in its dated note; the body still says "8.7 % of trials ... 11 % / 6 % ... 0.44 ... correlate 0.54". Replace the body (see below).

Alternative explanations: each result has one (stage 4: model's value on a switch; T8: movement or arousal, now confirmed; T9: spout preference). The stage 4 alternative should add licks (section 1). Code rules: `analysis/*` import `shared/*` only (switch rows in `shared/switch.py`, `trial_outcomes` moved unchanged);
`Settings` carry the switch and lick choices; `panel_switch.py`, `panel_laterality.py`, `panel_4b.py`, `panel_6c.py` read stored tables through `common.supp_table` / `supp6_table` and compute nothing; stage 4 and 6 refuse to write into `reorg/` without `--overwrite` (`guard_stored`, `_refuse_overwrite`); the builder's outputs sit in `r_figplan/`. PASS.

## Required fixes

1. T8 / stage 6 and stage 4: NE's pre-cue switch term does not survive pre-cue ME (+0.08 -> -0.03, 1/9, p 0.04; rank form -0.01, 4/9, n.s.). Change "NE is 0.07-0.08 z higher before a switch with every control" to "... with every control except pre-cue ME, which removes it" and replace the "alternative: not done" by the result.
2. Stage 4 part 1: the sentence that the negative rewarded `post` slope "is the tail of earlier rewards" is wrong for the tail alone (-0.20, 5/15, p 0.02); use the sentence in section 3 above. Same in `figure_plan_draft.md` section 15 and the plan row I-9 if repeated.
3. Stage 4 part 1: report switch x reward with the movement set (-0.09, 4/15, p 0.03; licks alone -0.095; with the tail -0.04, 5/15, n.s.) beside the previous-outcome and tail controls, and change "a switch lowers DA's response ... beyond the model's expected reward, the previous outcome and the seconds-scale reward history" to include "and about 60 % of it goes with the window's licks".
4. `figure_plan_draft.md` section 15 body: replace 8.7 %, 11 % / 6 %, 0.44, 0.54 by 9.1 % / 11.8 % / 6.1 % / 0.43 / 0.53 (or delete the note and keep one set).

## Wording changes

- S1: "DA's reward response is smaller on switch trials at equal RPE" -> "relative to the model's RPE: DA's response to a reward on the first trial after a switch is smaller (-0.24; -0.14 to -0.16 matched on Q_chosen and the previous outcome; a third of that on switches back to a side left 1-2 trials ago; 60 % goes with fewer licks); a wrong Q for the new side and a smaller response are not separable".
- S2: see section 3 sentence; "9/15, n.s." for +0.01 and the `change` +0.12 (9/15, n.s.) with the tail.
- S3: DA "falls to +0.020 (13/15) with the tail"; NE "survives the previous outcome and the tail, not pre-cue movement".
- S4: unchanged (DA after reward -0.46, 0-1/15 positive; NE after no reward +0.20, 9/9).
- L1: "+0.17 z after a contra choice, from the one-site mice (+0.35, 5/6, p 0.09) and +0.06 (6/9, p 0.13) in the mice with both sides" -> add "in the both-sided mice the mouse's right - left preference (SD 0.41, same sign at both sites, r 0.91) is four times the contra term (SD 0.09), so in one-site mice contra cannot be told from spout".

## Could not verify

Q matching is coarsened-bin only (no exact RPE or tail matching beyond the previous outcome); the model's Q on the new side after a switch cannot be checked against a better estimator here. The S4 "0/15" against my 1/15 comes from my averaging of a mouse's sites; I did not
reproduce the builder's exact one-row-per-mouse-trial rule. Panels' PNGs were not inspected; the figures' content equals the stored tables (equivalence table), which I did not re-derive for the panel scripts.
