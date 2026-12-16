# Check of T10 `tail_movement` (I-10, builder head e6224ad)

Checker branch `remote/dane-r-check-tail-movement`. Scripts in `docs/dane_reorg/check_tail_movement_code/`
(`c01_prep.py` own per-trial measures and lag designs from the record cache; `ck.py` own tail code; `k1.py`, `k2.py`,
`k3.py`, `k3b_check.py`, `k4.py`, `k4_joint.py`, `k4_debug2.py`, `k5.py`). Outputs in
`/root/capsule/scratch/dane/r_check_tail_movement/` (`k*_*.csv`). I did not call the builder's T10 functions. I used the
stage's loaders and stored tables (`site_trials`, `impulse_preds` incl. `pred_fir`, `impulse_kernels`), the record cache,
`trial_flags` / lick refractory mask for trial columns and kept licks, and the stage's `impulse_basis.event_tent_sums`
and `lsq` rule only in the K4 joint refit. DA = lateral NAc, 24 sites, 15 mice. Tail = mean pre-cue z after a rewarded minus
after an unrewarded previous trial, trials pooled per mouse, 5-20 s = mean of the 5-8, 8-13, 13-20 s bins. "p" = Wilcoxon over mice.

## Verdicts

| Check | Verdict |
|---|---|
| K1 recompute (observed tail, A, B) | Reproduced |
| K2 R1 confound | Differs: the +0.118 is 54-65 % after accounting for the previous outcome, and the "matched" claim holds only for the pooled mix |
| K3 A selection | Differs in part: ME level explains at most 4-17 % of the tail, the 57 % comes mostly from restricting to the lowest third; "still" trials are not unusual in Q, position or RT |
| K4 C transfer | Reproduced for C1 (joint fit), lower with the stage's reward prediction as covariate, higher and unstable under looser fit rules; the share rests on extrapolating to post-reward licking |
| K5 within-rewarded bound | Tail does move with concurrent movement (54 % with low ME, 121 % with top-third ME) |
| K6 wording | Four sentences too strong or incomplete (below) |

## K1. Recompute

Own rows (DA site-trials, `include`, previous trial responded, finite pre-cue level and gap; 258 sessions with ME and licks):

| Step | site-trials | trials | mice |
|---|---|---|---|
| latNAcc rows in the 258 sessions | 188,859 | 125,439 | 15 |
| included | 171,546 | 113,991 | 15 |
| previous responded, finite pre and gap | 166,080 | 110,343 | 15 |
| 5-60 s after previous outcome | 165,981 | 110,289 | 15 |
| after reward / after no reward | 79,620 / 86,361 | 52,714 / 57,575 | 15 |

Matches builder's `t10_counts` exactly (110,343; 110,289; 79,620 / 86,361; 52,714 / 57,575).

| Tail (z) | builder | checker |
|---|---|---|
| 5-8 s | +0.351 (15/15) | +0.351 (15/15) |
| 8-13 s | +0.204 (15/15) | +0.204 (15/15) |
| 13-20 s | +0.115 (15/15) | +0.115 (15/15) |
| 20-60 s | +0.059 (12/14) | +0.045 (11/13, p 0.001) |
| 5-20 s | +0.223 (15/15, p 0.0001) | +0.223 (15/15, p 0.0001) |

A (no late lick from 5 s to the cue, pre-cue ME 3 s in the session's lowest third of unique trials):

| | builder | checker |
|---|---|---|
| still 5-20 s tail | +0.127 (15/15), 57 % (median 57 %) | +0.127 (15/15), 57 % (median 60 %) when cells need 20 site-trials; +0.131 (13/13), 58 %, when cells need 20 unique trials |
| still rows after reward / no reward (5-20 s) | 11,353 / 33,072 (15 % / 39 %) | 11,353 / 33,072 |
| no late lick alone | 86 % | 86 % (+0.193, 15/15) |
| low ME alone (3 s) | 66 % | 66 % (+0.147, 15/15) |
| ME 2 s / ME 5 s | 61 % / 43 % | 62 % / 43 % |
| residual pre-cue ME 3 s, after minus no reward | +0.024 SD | +0.028 SD (12/13, p 0.0005); unrestricted +0.162 |

Note: the builder's 15/15 for A depends on counting the 20-trial cell rule in site-trial rows. Counting unique trials, two mice
(808057: 15 trials; 818580: 18 trials in the 13-20 s after-reward still cell) drop out and A is 13/13. Same size, fewer mice.

B (previous trial rewarded, 52,714 trials, 15 mice; dose z within session; bin and site x session effects, trial trend):

| Dose | builder slope | checker slope |
|---|---|---|
| licks 0-5 s | +0.071 (15/15, p 0.0001) | +0.0706 (15/15, p 0.0001) |
| ME 0-5 s | +0.005 (7/15, p 0.68) | +0.0051 (7/15, p 0.68) |
| lick-count thirds (7.5 / 10.9 / 15.6 licks) | 0.151 / 0.225 / 0.293 | 0.151 / 0.225 / 0.293 (15/15 each) |
| ME-0-5 s thirds | 0.208 / 0.242 / 0.219 | 0.208 / 0.242 / 0.219 |

Alternative explanation: none needed; the reproduction is to 3 decimals, so the code is not the problem. The questions are about interpretation.

## K2. R1 confound (6+ licks vs 1-2 licks, unrewarded trials)

Rows: kept responded trials with at least 10 s to the next go cue (so the 5-10 s window is complete): 115,123 kept responded
trials -> 29,423 trials -> 45,148 DA site-trials (29,203 trials), all 15 mice in every group. Groups (site-trials): 0 licks 1,755; 1-2 licks 11,767;
3-5 licks 5,966; 6+ licks 2,013; rewarded 23,647. (Builder used a time-resolved mean without this restriction; I get the same
size of effect: raw 6+ minus 1-2 +0.121 (15/15), rewarded minus 1-2 +0.307 (builder +0.118, +0.299).)

The confound is real. Share of each group's trials that follow a rewarded trial: 0 licks 18 %, 1-2 licks 36 %, 3-5 licks 48 %, 6+ licks 63 %,
rewarded trials 56 %. The model's reward-kernel load at the probe time (stage kernels, events before the trial's own outcome) is 0.038 higher for 6+
than for 1-2 licks (DA gain 1.03 per unit, i.e. +0.039 alone).

DA at 5-10 s, 6+ licks minus 1-2 licks, mean over mice (all 15 mice contribute):

| Adjustment | z | mice positive | p | remaining |
|---|---|---|---|---|
| raw mouse means | +0.121 | 15/15 | 0.0001 | 100 % |
| site x session effects | +0.116 | 15/15 | 0.0001 | 96 % |
| + previous-outcome category (rewarded / unrewarded / no response) | +0.079 | 15/15 | 0.0001 | 65 % |
| + reward-kernel load | +0.089 | 15/15 | 0.0001 | 74 % |
| + previous outcome + load | +0.078 | 15/15 | 0.0001 | 64 % |
| + previous outcome + load + Q_chosen + trial position | +0.065 | 14/15 | 0.0002 | 54 % |
| only trials after a rewarded trial | +0.077 | 12/15 | 0.001 | 64 % |
| only trials after an unrewarded trial | +0.056 | 13/14 | 0.0002 | 46 % |
| rewarded minus 1-2 licks, same last adjustment | +0.253 | 15/15 | 0.0001 | (raw +0.307) |

At the next go cue (trials 5-20 s later, pre-cue level; 38,268 site-trial rows): 6+ minus 1-2 licks +0.077 (13/15, p 0.002); with the stage's held-out
reward-tail prediction (`pred_fir`) as covariate +0.061 (13/15, p 0.008); plus previous outcome +0.055 (12/15, p 0.02). Rewarded minus 1-2 licks:
+0.161 raw, +0.026 (11/15, p 0.04) after the held-out reward-tail prediction. So at the next cue the reward model leaves little for rewarded trials but
a similar amount (+0.055 to +0.061) for 6+-lick unrewarded trials.

Do 6+ unrewarded trials really match rewarded trials in lick rate and ME at 2-10 s? Pooled over all trials: lick rate 0.68 vs 0.70 licks/s, ME 1.06 vs 1.03 SD (p 0.33, 0.39): yes.
Within subsets they do not:

| subset | trials | lick rate 2-10 s, 6+ minus rewarded | ME 2-10 s, 6+ minus rewarded |
|---|---|---|---|
| previous trial rewarded | 14,039 | -0.092 (p 0.11) | -0.124 SD (p 0.003) |
| previous trial unrewarded | 14,220 | +0.071 (p 0.90) | +0.251 SD (p 0.58, 14 mice, wide spread) |

So the pooled match is a mixture: 6+ trials after a rewarded trial lick and move less than rewarded trials; after an unrewarded trial they move more.

Verdict: the +0.118 is not a clean "licking and movement without reward". About 35-46 % of it goes with the previous outcome and trial history; +0.055 to +0.079 remains
(15/15 or 14/15 mice, so the sign survives). Rewarded trials stay +0.20 to +0.25 above 6+ trials. Alternative explanation for what is left: expectation (higher Q_chosen), which I
only adjusted linearly.

## K3. Test A selection

Per-mouse tail at 5-20 s, builder's rule reproduced at 58 % (cells by unique trials, 13 mice), 57 % (cells by site-trials, 15 mice).

| Variant | tail 5-20 s | share | mice (pos) | rows after reward / no reward |
|---|---|---|---|---|
| A, thirds within session (builder) | +0.131 | 58 % (median 60 %) | 13 (13) | 11,432 / 33,205 |
| (a) thirds within session x previous outcome, + no late lick | +0.169 | 76 % (median 76 %) | 14 (14) | 18,129 / 24,648 |
| (a) thirds within session x previous outcome, no late-lick rule | +0.186 | 83 % | 15 (15) | 25,540 / 28,039 |
| (b) weights to rewarded-previous ME 3 s distribution (5 quantile bins within mouse and bin), no late lick on both | +0.186 | 83 % (median 87 %) | 15 (15) | 54,287 / 71,177 |
| (b) same, 10 bins | +0.187 | 84 % | 15 | same |
| (b) same, ME 5 s | +0.183 | 82 % | 15 | same |
| (b) same, ME in session percentile | +0.181 | 81 % | 15 | same |
| (b) weights only, no late-lick rule | +0.215 | 96 % (median 95 %) | 15 | 76,997 / 84,534 |

(a) Thirds per previous-outcome group do not make ME comparable: they equalise rank, not level, so the after-reward still rows have 0.147 SD higher pre-cue ME (14/14) than the
after-no-reward ones, and the residual ME difference grows from +0.028 (session thirds) to +0.147. That variant is not a test. (b) The matching does remove the ME difference
(weighted ME 3 s 0.939 after reward vs 0.945 after no reward; unrestricted +0.162 SD) and keeps 83 % of the tail with no late lick on both sides, 96 % with weights alone.
So the pre-cue ME level explains about 4 % (alone) to 17 % (with no late lick) of the tail; the remaining drop to 57 % arises from restricting to the lowest ME third. Low-ME-only gives
66 %, matched-ME gives 96 %: restricting to low-ME trials removes more tail than equalising ME does, so that part is a selection effect (which trials are quiet after a reward), not ME.

(c) Do still trials differ between the groups? (unique trials, mouse means; after reward minus after no reward)

| Variable | still diff | unrestricted diff |
|---|---|---|
| Q_chosen | +0.326 (15/15, p 0.0001) (0.537 vs 0.211) | +0.344 (15/15) |
| trial number / session length | +0.027 (12/15, p 0.08) | -0.0006 (9/15) |
| reaction time of the current trial, s | -0.016 (2/15, p 0.003) | -0.024 (0/15, p 0.0001) |

Still trials differ like all trials do (higher expected value after reward). Adjusting does not raise the share: share of the still tail over the unrestricted tail, same covariates:
none 59 % (13 mice) ; Q_chosen 48 % (tails 0.049 / 0.101); trial position 61 %; Q_chosen + position 51 % (tails 0.053 / 0.103); with site x session effects 54 %, 36 %, 56 %, 40 %.
Q_chosen is partly the reward tail (it halves the unrestricted tail), so those shares are lower bounds on a pure movement reading, and 36-61 % brackets the effect of covariates.

Verdict: the 57 % is reproducible, but it should not be read as "43 % goes with movement". Matching ME and licks (not thresholding) keeps 83 %.

## K4. Test C, independent refit

Own code: per mouse, 5 folds by session (stage's fold rule), near-OLS (the stage's per-column 1e-4 ridge rule), lag bins as the builder's (0-1 ... 20-30 s, licks and ME), movement demeaned within site x session,
trend. Rows: DA impulse rows with finite pre and held-out prediction in the 258 sessions, 187,680 site-trials, 15 mice. Tail rows as K1 (5-20 s, 165,981 site-trials; the C tail uses cells by unique trials).
The first version of my refit demeaned over all rows before subsetting (fit-subset rows then carry an offset the model has no intercept for) and gave 81 % for the far-from-reward rule; fixed by demeaning inside the fit subset, as the stage does.

| Fit (weights from ... applied to all movement) | movement-predicted tail 5-20 s | mice positive | share (median) | applied to reward-free movement only |
|---|---|---|---|---|
| **builder C1** (stage's reward tent sums + reward-free movement, joint) | +0.050 | 14/15 | 22 % (16 %) | -0.037 |
| **checker J1**: own tent-sum reward terms + reward-free movement, joint | +0.0455 | 13/15 | 20 % (15 %) | -0.030 |
| checker V1: stage's held-out reward prediction (`pred_fir`) as covariate (coef 0.98) + reward-free movement | +0.026 | 11/15 | 11 % (7 %) | -0.010 |
| checker V1o: `pred_fir` as offset | +0.034 | 13/15 | 15 % (13 %) | -0.015 |
| checker V1x: reward-free movement, no reward term | -0.082 | 3/15 | -37 % | +0.141 |
| (a) V1, drop the 0-1 and 1-2 s bins | +0.028 | 9/15 | 12 % (15 %) | -0.015 |
| (a) V1o, drop 0-2 s | +0.033 | 11/15 | 15 % (13 %) | -0.017 |
| (b) weights from rows after a not-rewarded previous trial (+ `pred_fir`) | +0.086 | 15/15 | 38 % (39 %) | -0.028 |
| (b) same, drop 0-2 s | +0.088 | 15/15 | 39 % (40 %) | -0.029 |
| (b2) rows with no reward in the last 30 s, all movement, no reward term (builder C2: +0.041, 18 %) | +0.084 | 15/15 | 38 % (35 %) | -0.031 |
| (b2) no reward in 20 s (builder C2: +0.071, 32 %) | +0.095 | 15/15 | 43 % (41 %) | -0.034 |

(a) Dropping the movement in the pre-cue second and the one before changes nothing (11 -> 12 %, 15 -> 15 %): the transfer does not come from concurrent movement.
(b) Looser fit rules give larger shares (38-43 %), against the builder's C2 18 % / 32 %. My C2-like weights match the builder's for ME and for the 0-3 s lick lags, and are 1.5-2 times
larger at 3-13 s lick lags (mine 0.020 / 0.014 / 0.005; builder 0.014 / 0.007 / 0.001), which I could not trace (candidates: reward-time definition in the "no reward in 30 s" flag, extra rewards). The
spread, 11 % to 43 %, is itself the result: the share depends on which rows fit the weights, so the lick weight is not pinned down. Also, rows far from a reward are confounded by the slow reward tail (DA still carries the 20-60 s tail kernel, and movement tracks reward rate),
which pushes the looser-rule shares up (lick weights partly proxy reward history).

Non-additivity (builder: reward part +0.271 + movement part +0.050 = +0.321 vs observed +0.223). I reproduce it: reward terms +0.262, movement +0.0455, sum +0.307 vs +0.223 (the reward-only model gives +0.2365).
It is not an artifact of demeaning: observed tail raw +0.2232, demeaned within site x session +0.2253. It is a structural double count. In the fit, all movement within 15 s after a reward is set to zero
so the reward terms absorb consumption licking; the held-out weights are then applied to all movement including that consumption licking. The decomposition makes it visible: the same weights applied to reward-free movement only predict
a negative tail (-0.030 to -0.037, builder's own `C1, reward-free movement only` row, not discussed in the document), so the whole positive +0.046 to +0.050 comes from the licks and ME in the 15 s after rewards, where the weights are extrapolated and where
the reward terms already stand for the consumption licking. The reward part must also rise from +0.2365 (reward-only) to +0.262 to offset the negative far-movement contribution. Both effects mean the share (20-22 %) is more likely overstated than understated as
an *independent* contribution beyond the reward terms; as a share of the joint fit's own total (0.0455 / 0.307) it is 15 %. It could be understated only if reward-free licks carry less DA per lick than consumption licks, which the data here cannot test.

Shifted-movement control: reproduced in the stage's tables (0.0000); I did not rerun it (the builder's shift is in `t10_c_shift_summary`).

Verdict: C1 reproduces (20 % vs 22 %). The stable statement is "roughly 10-20 % with the reward terms taken from the reward model", not 22 %, and any figure above that depends on the fit rule.

## K5. Bound from the rewarded side

After-reward trials restricted, after-no-reward side unrestricted (so the comparison is against the same denominator), 5-20 s, per mouse paired ratio to the same mouse's unrestricted tail (+0.223 on these mice):

| After-reward subset | tail | mice (pos) | ratio of means | per-mouse median ratio | mice with ratio < 1 | p ratio vs 1 |
|---|---|---|---|---|---|---|
| no late lick and lowest ME-3 s third (session thirds), 11,432 rows | +0.097 | 15 (14) | 43 % | 40 % | 15/15 | 0.0001 |
| no late lick only, 54,287 rows | +0.182 | 15 (15) | 82 % | 84 % | 15/15 | 0.0001 |
| lowest ME third only, 15,965 rows | +0.121 | 15 (15) | 54 % | 54 % | 15/15 | 0.0001 |
| highest ME third, 35,350 rows | +0.264 | 14 (14) | 121 % | 120 % | 2/14 | 0.002 |
| highest ME third and no late lick, 25,248 rows | +0.226 | 7 (7) | 109 % | 109 % | 2/7 | 0.30 |
| both sides restricted (A) | +0.128 | 15 (15) | 57 % | 60 % | 14/15 | 0.0001 |

Tail by ME third among after-reward trials only (thirds within session and outcome): lowest 57 %, top 119 %. Per-bin the picture is the same (5-8 s: 47 % still, 116 % top-ME third).
So within after-reward trials the DA level moves with concurrent movement: +0.033 per SD of pre-cue ME 3 s (13/15, p 0.001), +0.017 (12/15) with post-reward licks in the model; post-reward lick count +0.068 (15/15)
in the same model; post-reward ME 0-5 s **negative** once licks and pre-cue ME are in (-0.044, 2/15, p 0.0003). A reward after which the mouse is still keeps 43 % of the tail on the reward side alone, not near zero, so a large part of the
tail is present without much concurrent movement; at the same time a quiet third loses about half and a restless third gains about a fifth, so movement is not irrelevant. The builder's "ME does not" statement is true only of post-reward ME.

## K6. Wording

1. Item 6 of "Answer in brief" and the C reading: "Movement weighted as it acts without reward predicts about a fifth of the DA tail ... 22 %, 14/15 mice; 18-32 % with weights fitted far from rewards; 0 % shifted."
   Not backed as a stable number: the checker refit gives 20 % (joint), 11-15 % (stage's reward prediction), and 38-43 % with looser rules; the +0.050 comes entirely from the 15 s after rewards, where the weights were not fitted (reward-free movement alone: -0.037, in `t10_c_summary` but not in the text).
   Replace with: "Weights fitted on movement more than 15 s from a reward, applied to the licking and movement after rewards, predict +0.05 z (about a fifth) of the +0.22 tail; refits give 11-43 % depending on the reward term and fitting rule, and the prediction comes entirely from the 15 s after rewards, where the weights are extrapolated and the reward terms already absorb consumption. It is a rough scale, not an estimate."
2. "On still trials ... the tail keeps 57 % (15/15)". The 15/15 depends on counting cells in site-trials (13/13 by unique trials). Say "57 % (15/15 by site-trial cells; 58 %, 13 mice by unique-trial cells)". And the reading "movement's share of about two fifths (A's loss, which also includes selection)" in "T10 in brief": matching ME (and no late lick) keeps 83 % (96 % ME alone), so 43 % loss is mostly selection of quiet trials. Replace the "bracket between a fifth and two fifths" sentence with: "C gives about a tenth to a fifth; restricting to still trials removes 43 %, but equalising pre-cue ME removes only 4 %, and no late lick 14 %, so the restriction mostly selects trials, not movement."
3. "within rewarded trials it grows with lick count (+0.071 ...; an upper bound on movement's part) but not with post-reward ME (+0.005, 7/15)". A positive slope is not an upper bound (value/consumption, and measurement noise could also bias it down). And the tail does grow with concurrent pre-cue ME within rewarded trials (+0.033/SD, 13/15; low-ME third keeps 54 %, top third 121 %). Replace with: "grows with lick count after the reward (+0.071 per SD, 15/15) and with pre-cue ME (+0.033 per SD, 13/15), but not with post-reward ME alone (+0.005, 7/15; -0.044 once licks are in the model); the lick slope also carries value and consumption."
4. R1 reading: "Unrewarded trials with 6+ licks lick and move as much as rewarded trials from 2 to 10 s ... DA ... +0.118 above the 1-2-lick trials." The pooled match is a mixture of previous outcomes (63 % of 6+ trials follow a rewarded trial vs 36 % of 1-2-lick trials); within subsets 6+ trials are below rewarded trials after a reward (ME -0.12 SD) and above after no reward (+0.25 SD). After previous outcome, kernel load, Q_chosen and trial position, +0.065 (14/15) remains. Replace with "+0.12 raw, +0.065 to +0.08 after accounting for the previous outcome and reward history".
5. "The observed tail exceeds the movement prediction in 15/15 mice" tells little because C1 is demeaned and compared with a tail that the reward part already fills (the reward part alone is 107 %). Say that the two parts overshoot the observed tail instead.
6. "Alternative explanations" lines: add the previous-outcome confound for R1 and the selection effect for A (the doc raises engagement and value but not the 83-96 % matching result).

## Best-supported statement

How much of the DA reward tail at 5-20 s can movement account for? A range of about 10 % to 20 % of the +0.223 z (0.025 to 0.05 z) as an additive part on top of a reward model, with the low end taking the stage's own held-out reward prediction as the reward part (11-15 %) and the high end the joint fit with
reward terms refitted (20-22 %); about 15 % if expressed against the joint fit's own total. Up to about 40 % if one fits movement weights only far from rewards and gives the reward tail no term (38-43 % in my refit, 18-32 % in the builder's), but that figure is confounded with the slow reward tail and varies by fit rule, so I would not use it. The restriction tests give
the same ceiling from a different direction: still trials keep 57 %, but equalising pre-cue ME keeps 83-96 %, and the quiet third of rewarded trials keeps 54 %, so concurrent ME and post-reward licking together plausibly govern a quarter to a half of the tail at most, while at least half the tail
remains where movement is low or matched. None of the tests isolates movement from consumption/reward (licking does not occur without reward in this task), so the upper end is an upper bound on what any movement account could claim, and the lower end assumes reward-free licks transfer.

## What I did not do

- I did not rerun the circular-shift control (stage's 10 shifts, ~0).
- I did not trace why my C2-like (far-from-reward) fits give weights 1.5-2 times the builder's on 3-13 s lick lags.
- NE was not checked.
- R1 uses trials with at least 10 s to the next cue (29,423 of 115,123 kept responded trials), which selects long inter-trial intervals; the builder's windows are time-resolved and not restricted this way.
- My reward-kernel load uses outcome time for rewarded trials (not the reward-delivery time) and the stage's R/U/N kernels of the fir model.

## Choices I made

| Choice | Alternative | Matters? |
|---|---|---|
| Cells by unique trials (20) for the main A numbers; site-trial cells shown as well | Site-trial cells only (builder) | Changes mice from 15 to 13, not the size |
| K2: trials with a complete 5-10 s window before the next cue | Window truncated at the next cue | Probably small for the contrast, but changes the sample to long gaps |
| K2: previous-outcome 3-level dummies, kernel load from the stage's R/U/N kernels at the probe time | Finer history terms | Could remove more of the remainder |
| K3b: 5 quantile bins of the rewarded distribution, within mouse and bin | Session-level matching, propensity weights | Ranges 81-84 % over variants |
| K4: reward term as the stage's held-out `pred_fir` (covariate or offset) and my own tent-sum joint fit | Only the stage's joint fit | Shares 11-20 %, matters |
| K4: near-OLS (stage's 1e-4 per-column ridge) and the stage's folds | Stronger ridge | Not tested; large weights at empty bins can matter |
| K5: ratio to the same mouse's unrestricted tail with no-reward side unrestricted | Both sides restricted (also shown) | Changes 43 % to 57 % |
