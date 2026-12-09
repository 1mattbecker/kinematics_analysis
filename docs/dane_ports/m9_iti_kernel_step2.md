# M-9 `iti_kernel_prediction`, step 2: shifted-ME null, raised-cosine kernel, side camera, ME + lick kernel

_2026-12-09, branch `remote/dane-m9-iti-kernel`. Step 1 is `m9_iti_kernel_raw.md`. Code:
`code/dane/analysis/iti_kernel_step2.py`, `code/dane/fig/fig_iti_kernel_step2.py`. Outputs:
`/root/capsule/scratch/dane/m9/step2/` (tables, `run.log`, `counts.csv`), figures in `.../step2/figures/`.
The main run takes 56 min on 15 workers (100 shifts × 6 variants). The fixed-kernel null (`--fixed-null`) takes
4 min. S-4 table: `scratch/dane/s4/trial_table/` (version 2: 40 ms lick refractory, per-window lick counts). Only
trial flags, `RPE_earned`, `rt` and window values are read from it, and these are the same as in v1._

Matt's decisions (2026-12-09), done in this order:

1. shifted-ME null for the raw → residual change;
2. ITI start stays outcome + 3 s;
3. raised-cosine lag basis;
4. side-camera check;
5. ME + lick kernel fit on all non-outcome samples (no free gain).

**Reproduction check.** The `raw_bottom` variant reproduces step 1:

- RPE terms differ from step 1's `rpe_sessions.csv` by ≤ 1e-14;
- R² values are identical.

**Shortcut for the change.** Window values and `fit_rpe_terms` are linear in the trace, so raw − residual equals the
prediction's own term exactly. The null of the change is therefore the null of the prediction's term.

## Variants

| name | ME | lags | fit samples |
|---|---|---|---|
| `raw_bottom` | bottom whole frame | 81 raw lags −1…+3 s (step 1) | lick-free ITI (step 1) |
| `cos_bottom` | bottom | 12 raised cosines | lick-free ITI |
| `cos_side` | side whole frame (`SideCameraRight`) | 12 raised cosines | lick-free ITI |
| `cos_whiskerpad` | side camera `whiskerpad_box` ROI | 12 raised cosines | lick-free ITI |
| `cos_bottom_nonout` | bottom | 12 raised cosines | every sample except [outcome, outcome + 3 s) of responded trials |
| `cos_bottom_lick_nonout` | bottom + lick rate | 12 raised cosines each | same non-outcome samples |

- **Raised cosines.** Centres are linearly spaced from −1 to +3 s (spacing 0.364 s). Each bump has a half-width equal to
  the spacing. The bumps sum to 1 between −1 and +3 s and taper to 0 at −1.35 and +3.35 s.
- **Lick rate.** Licks/s in the 20 Hz bins, both spouts, with a 40 ms refractory filter (as S-4 v2).
- **Non-outcome samples.** Licks, the go cue → outcome period and no-response trials all stay in the fit.
- **ME + lick variant.** This is Matt's item 5. The ME-alone variant on the same samples is its control.

## n at every filter

| step | sessions | mice | sites | other |
|---|---|---|---|---|
| session table (DANE_bilateral) | 296 | 15 | | |
| usable bottom ME, site rule (step 1) | 258 | 15 | 36 (PL 10 / 9 mice, latNAcc 24 / 15, medNAcc 2 / 2) | |
| − 7 `poor_model_fit` sessions (no RPE; kernels now fit only where RPE rows exist) | 251 | 15 | 36 | 543 site × session fits (step 1: 557) |
| RPE rows (M-7 trial set) | 251 | 15 | 36 | 242,511 site × session × trial rows (as step 1) |
| PL / latNAcc / medNAcc site × sessions | 105 / 251 / 53 | 9 / 15 / 2 | 10 / 24 / 2 | |
| lick-free ITI, raw-lag fit | 258 | | | 7,190.9 min (median 28.9 per session) |
| lick-free ITI, cosine fits (valid-lag margin 0.35 s wider at both session ends) | 258 | | | 7,189.7 min |
| non-outcome samples (variants 5) | 258 | | | 13,075 min (median 50.3 per session) |
| outcome period (0–2 s, kept trials; transfer R²) | 258 | | | 3,820 min |
| licks, raw → after 40 ms refractory | 258 | | | 1,054,541 → 1,036,232 |
| **side check:** sessions with usable bottom **and** side camera | 224 | 14 | | |
| side check: site rule (≥ 5 such sessions) | 220 | 13 | 31 (PL 8 / 7, latNAcc 21 / 13, medNAcc 2 / 2) | 5 sites dropped: 809491 latNAcc(L), 815334 PL(L)/(R), 818586 PL(L), 818586 latNAcc(L) |
| side check: with RPE rows | 214 | 13 | 31 | 458 site × sessions; PL 72, latNAcc 214, medNAcc 52 |
| side check vs full set | −37 sessions | −2 mice (809487, 818586) | −5 | PL 105 → 72 site × sessions, 9 → 7 mice; latNAcc 251 → 214, 15 → 13 |
| side-check ITI (lick-free) | 220 | | | 6,092 min |
| whisker-pad ROI | every side-check session has it | | | same rows as side |

All side-check comparisons (bottom / side / whisker pad, `@side_set`) use the identical site × session rows.

## 1. Shifted-ME null (`m9s2_1_null.png`, `m9s2_1b_null_mice_PL.png`, `null_summary.csv`, `null_fixed_summary.csv`)

**Refit null (as asked).**

- Within each session, ME is circularly shifted by 100 offsets drawn uniformly from [30 s, session length − 30 s]. The
  same offsets are used for every site and variant of the session.
- For each offset the kernel is refit on the same ITI samples, and the prediction's RPE terms are taken
  (session → site → mouse).
- **Result: the null is degenerate.** A kernel fit on unaligned ME is close to 0, so its prediction is close to a
  constant. The pooled 95% interval is within ±0.004 for every term, region and variant. Every observed NE change lies
  outside it (two-sided p = 0.02, the floor for 100 shifts). So any ME-shaped subtraction a refit can produce from
  misaligned ME removes nothing; the observed drop needs ME aligned to the signal. This answers the question as posed,
  but it is a weak test.

**Fixed-kernel null (added).** Each site × session's own fitted kernel is applied to the same 100 shifted ME traces, with
no refit. This keeps the amplitude and shape of the subtraction and only breaks its alignment to the trials. It asks
whether subtracting a movement-sized, ME-shaped trace at the wrong times would shift the RPE terms as much.

Step 1 kernel (`raw_bottom`). Each cell: observed change (mouse mean, raw − residual) [fixed-kernel null 2.5–97.5 %];
mice whose change exceeds their own null 95th percentile.

| | NE, PL (9 mice) | DA, latNAc (15 mice) |
|---|---|---|
| reward, late | **0.77** [−0.04, 0.05]; 9/9 | 0.019 [−0.008, 0.005]; 9/15 |
| reward, full | 0.56 [−0.04, 0.04]; 9/9 | 0.029 [−0.008, 0.004]; 10/15 |
| RPE \| rewarded, early | **0.22** [−0.06, 0.05]; 7/9 | −0.010 [−0.006, 0.009]; 4/15 |
| RPE \| rewarded, full | 0.12 [−0.06, 0.04]; 6/9 | 0.031 [−0.004, 0.009]; 11/15 |
| RPE \| unrewarded, early | 0.15 [−0.04, 0.05]; 6/9 | −0.017 [−0.005, 0.010]; 5/15 |
| RPE \| unrewarded, full | **0.15** [−0.04, 0.05]; **4/9** | 0.030 [−0.003, 0.009]; 9/15 |
| RPE \| unrewarded, late | 0.14 [−0.05, 0.04]; 4/9 | 0.046 [−0.004, 0.009]; 11/15 |

**Pooled over mice.** Every NE change is outside the fixed-kernel null: observed percentile 100 (0 for the negative early
reward term), p = 0.02. The DA changes are tiny but also mostly outside the DA null, which is narrow because the DA
kernel is small.

**Per mouse** (NE RPE | unrewarded, full):

- 4 of 9 mice exceed their own null 95th percentile (800886, 818585, 820688, 820691).
- 809491 goes the other way (−0.07).
- The other 4 sit inside wide per-mouse nulls (±0.1–0.2).

So the pooled NE RPE | unrewarded drop is outside chance, but it rests on about half the mice. The reward and
RPE | rewarded early changes are more uniform (9/9 and 7/9).

**All variants.** The same holds for every variant: every NE change is outside the fixed-kernel null, p = 0.02. The one
exception is the side camera's early-window reward term (0.02, p = 0.61), which is near 0 anyway.

*Alternative:*

- Both nulls break only the timing between ME and signal. They do not separate "ME drives NE" from "a cause shared by
  outcome-period ME and NE".
- A null that shuffles ME across trials of the same outcome would test whether the trial-by-trial ME–RPE covariation is
  what carries the change. The shifted nulls do not test that.

## 2. ITI start

Unchanged (outcome + 3 s; go cue + 3 s on trials without a response).

## 3. Raised-cosine basis vs raw lags (`m9s2_2_kernels.png`, left column; `fit_summary.csv`)

Mean over mice:

| | NE raw lags | NE cosines | DA raw lags | DA cosines |
|---|---|---|---|---|
| ITI R², in sample | 0.319 | 0.316 | 0.098 | 0.087 |
| **ITI R², held out (5 blocks)** | **0.305** | **0.303** | **0.063** | **0.052** |
| transfer R² (outcome 0–2 s) | 0.207 | 0.208 | −0.241 | −0.239 |
| transfer shape r² | 0.370 | 0.370 | 0.068 | 0.076 |
| outcome offset (z) | −0.276 | −0.276 | +0.639 | +0.640 |

**NE kernel.** It has the same shape: peak at about +0.1 s, a small undershoot at 0.8–1.2 s, and a small dip just before
0. The **+3 s edge spike is gone**. The raw kernel's last lag is −0.02; the cosine kernel tapers smoothly to 0.

**DA kernel.** The raw edge spike at +3 s (+0.018) is gone too. But 12 linearly spaced cosines (spacing 0.36 s) cannot
follow DA's fast dip and rebound, which are about 0.4 s apart:

- The raw kernel dips to −0.033 at +0.25 s and peaks at +0.65 s.
- The cosine kernel dips to −0.013 at +0.1 s and peaks at +0.8 s, and adds a bump at −0.3 s.
- Held-out R² falls from 0.063 to 0.052.

**RPE terms are unchanged** to about 0.005 in every cell. Examples:

- NE residual RPE | unrewarded, full: 0.031 → 0.032.
- NE residual RPE | rewarded, full: 0.208 → 0.208.
- NE residual reward, late: −0.529 → −0.528.
- DA: identical within 0.01.

So the edge artefact did not affect any step-1 conclusion.

*Alternative:* the RPE terms may be insensitive to the basis only because the outcome-period prediction is dominated by
the 0–0.5 s lobe, which both bases capture. A basis with better resolution near 0 (log-spaced) could change the DA
prediction. DA's prediction carries almost no RPE either way.

## 4. Side camera (`m9s2_2_kernels.png`, middle column; `m9s2_3_rpe_*.png`, right block)

**Sample.** Side-check set: 214 sessions, 13 mice. NE has 72 site × sessions, 8 sites, 7 mice (809487 and 818586 drop
out). DA latNAc has 214 site × sessions, 13 mice.

**NE (PL, 7 mice).** Mean over mice, same rows for every camera:

| | bottom | side whole frame | whisker pad |
|---|---|---|---|
| ITI R², held out | 0.276 | 0.271 | 0.270 |
| transfer R² | 0.213 | **0.285** | 0.215 |
| transfer shape r² | 0.346 | 0.373 | 0.302 |
| **outcome offset (z)** | **−0.232** | **−0.125** | **−0.117** |
| residual reward, late | −0.506 (1/7 > 0) | −0.282 (1/7) | −0.391 (1/7) |
| residual RPE \| rewarded, full (raw 0.315) | 0.203 (p 0.031) | 0.171 (0.031) | 0.186 (0.016) |
| residual RPE \| rewarded, early (raw 0.200) | 0.031 (0.81) | 0.065 (0.38) | 0.007 (0.94) |
| residual RPE \| unrewarded, full (raw 0.194) | 0.031 (0.58) | 0.073 (0.22; 4/7) | 0.036 (0.58) |

**The outcome-period over-prediction about halves with either side-camera trace** (−0.23 → −0.12 z). With the side whole
frame the transfer R² rises from 0.21 to 0.29. The negative reward term on the residual shrinks accordingly but stays
negative (1/7 mice > 0).

The kernels have almost the same shape and size as the bottom camera's (all on the `floor_sd` scale). The difference is
therefore in what each trace sees during consumption: the side camera responds less to licking per unit of ITI movement.

The RPE conclusions do not change:

- RPE | unrewarded is gone on every camera's residual. The side camera keeps a little more (0.07, n.s.).
- RPE | rewarded full / late survives on every camera (0.17–0.20, p ≤ 0.031).
- RPE | rewarded early is gone on every camera.

M-7's covariate version with each camera's own ME window value gives the same picture:

- RPE | unrewarded, full: 0.040 (bottom), 0.076 (side), 0.071 (pad), all n.s.
- RPE | rewarded, full: 0.21 / 0.18 / 0.21, all p ≤ 0.031.

**DA (13 mice).** Every camera gives the same answer: transfer R² ≈ −0.25, offset +0.65, residual terms within 0.02 of
bottom.

*Alternative:* the side camera may sit lower on the NE over-prediction partly because its `floor_sd` scale differs during
licking bouts (its SD is set by different movements). A scale difference alone, not a different body part, could lower
the predicted outcome-period NE.

## 5. ME + lick kernel on all non-outcome samples (`m9s2_2_kernels.png`, right column; `m9s2_3_rpe_*.png`)

The fit uses 13,075 min (vs 7,190 min of lick-free ITI) and includes 1.04 M licks.

**Fit, transfer and residual terms.** Mean over mice; cells with a p are mean (Wilcoxon p; mice > 0):

| | NE: ITI kernel (cos) | NE: ME, non-outcome | **NE: ME + lick** | DA: ITI kernel | DA: ME, non-outcome | **DA: ME + lick** |
|---|---|---|---|---|---|---|
| R² on the fit samples, held out | 0.303 | 0.347 | 0.357 | 0.052 | 0.061 | 0.142 |
| R² on the lick-free ITI (in sample) | 0.316 | 0.306 | 0.312 | 0.087 | 0.002 | 0.073 |
| transfer R² | 0.208 | 0.322 | **0.356** | −0.239 | −0.069 | **0.277** |
| outcome offset (z) | −0.276 | −0.143 | **−0.001** | +0.640 | +0.515 | **+0.291** |
| residual reward, late | −0.528 (0.008; 1/9) | −0.442 (0.008) | **−0.187 (0.13; 2/9)** | 0.918 | 0.818 | **0.425 (0.022; 10/15)** |
| residual reward, full | −0.391 | −0.331 | −0.144 (0.20) | 0.967 | 0.880 | 0.429 (0.0006) |
| residual RPE \| rewarded, early | 0.037 (0.43) | 0.063 (0.16) | 0.058 (0.16; 6/9) | 0.208 (0.048) | 0.187 (0.083) | **0.288 (0.018; 13/15)** |
| residual RPE \| rewarded, late | 0.265 (0.008) | 0.283 (0.004) | **0.235 (0.008; 8/9)** | 0.065 (0.45) | 0.072 | 0.148 (0.083) |
| residual RPE \| rewarded, full | 0.208 (0.008) | 0.228 (0.008) | **0.190 (0.008; 8/9)** | 0.101 (0.25) | 0.100 | 0.183 (0.055; 10/15) |
| residual RPE \| unrewarded, early | −0.022 | −0.006 | −0.010 (0.13) | 0.106 (0.11) | 0.102 | **0.245 (0.003; 13/15)** |
| residual RPE \| unrewarded, late | 0.050 (0.36) | 0.069 (0.074) | 0.049 (0.13; 6/9) | 0.425 (6e-5) | 0.419 | 0.403 (6e-5; 15/15) |
| residual RPE \| unrewarded, full | 0.032 (0.43) | 0.050 (0.16) | **0.034 (0.36; 6/9)** | 0.345 (6e-5) | 0.340 | 0.364 (6e-5; 15/15) |

Raw values (step 1): NE reward late 0.243, RPE | rewarded full 0.332, RPE | unrewarded full 0.177; DA reward full 0.995,
RPE | unrewarded full 0.377, RPE | rewarded full 0.134 (p 0.17).

**NE.**

- **The over-prediction disappears.** The outcome offset goes from −0.28 to 0.00 z, and the transfer R² is 0.36, close to
  the outcome-fit reference (0.39).
- About half of that comes from fitting ME on all non-outcome samples, licking included (offset −0.14). The rest comes
  from the lick kernel, which is negative at 0.3–0.6 s after a lick (−0.006 z per lick/s per lag). During bouts this
  cancels part of the ME drive.
- With the offset gone:
  - the residual reward term is no longer significant (−0.19, p 0.13);
  - **RPE | unrewarded stays gone** (0.034, n.s.; the prediction alone carries 0.143, p 0.008);
  - **RPE | rewarded late / full survives** (0.19–0.24, p 0.008, 8/9 mice), as with every other variant.
- So the step-1 NE answer does not depend on the over-prediction.

**DA.**

- The lick kernel is large: positive from −0.3 to +0.1 s around a lick, then negative at about +0.5 s. It takes about
  half of the reward term (residual 0.43 vs raw 1.00) and gives a positive transfer R² (0.28).
- RPE | unrewarded late / full is unchanged (0.36–0.40, 15/15 mice).
- The early-window RPE slopes rise on the residual: RPE | unrewarded early 0.10 → 0.25 (p 0.003), RPE | rewarded early
  0.21 → 0.29 (p 0.018). This is because the ME + lick prediction has negative early RPE slopes (−0.15 and −0.09): it
  predicts more early DA on low-RPE trials, presumably from their licking or ME right after the outcome (not checked
  directly).

The fixed-kernel null for this variant: every NE and DA change lies outside it (DA reward full 0.57 vs [−0.016, 0.015];
15/15 mice).

*Alternatives:*

- **DA lick kernel.** The non-outcome samples include the go cue → choice period, where DA's cue response and the
  anticipatory and choice licks coincide. The lick kernel can absorb cue-evoked DA and then "predict" DA at consumption
  licks. The halving of the DA reward term is therefore an upper bound on what licking explains.
- **NE negative lick kernel.** It could be a correction for ME over-scaling during bouts (the same gain issue as in step
  1), not an effect of licking on NE.
- **Rise of the DA early RPE slopes.** It could come from the lick kernel's lead (−0.3 s), which assigns pre-lick DA to
  licks.

## Summary

- **NE RPE | unrewarded** is removed by every movement kernel tried:
  - raw lags or cosines;
  - bottom, side or whisker pad;
  - ITI-only or non-outcome fits, with or without licks.

  The change is outside both shifted-ME nulls when pooled, but exceeds the per-mouse fixed-kernel null in only 4/9 mice.
- **NE RPE | rewarded** (late / full) survives every variant at 0.17–0.24 (about 55–70 % of raw), p ≤ 0.031. Its early
  window is always taken by the prediction.
- **The NE outcome over-prediction** is halved by the side camera and removed by the ME + lick fit. Removing it does not
  change the RPE answers.
- **DA RPE | unrewarded** is untouched by any variant. The DA reward term is halved only when a lick kernel is fit.
- **The raised cosines** remove the +3 s edge artefact and change nothing else for NE. They under-resolve DA's fast
  biphasic kernel.

## Open questions for Matt

1. **Null.** The refit null you asked for is degenerate (a kernel fit on misaligned ME is ~0). I added a fixed-kernel
   null (each site's own kernel on shifted ME). Is that the null you want, or a trial-shuffle null? A trial-shuffle null
   would swap ME between trials of the same outcome and test whether the trial-by-trial ME–RPE covariation carries the
   change.
2. **NE RPE | unrewarded per mouse.** It clears its own null in 4/9 mice; 809491 goes the other way. Report it as a
   population result only?
3. **Default kernel for M-9.** Options:
   - ME + lick on non-outcome samples: no NE offset and the best transfer, but the DA lick kernel may absorb cue DA;
   - side camera: half the offset, but NE loses 2 of 9 mice;
   - keep the ITI bottom kernel as the conservative version.
4. **DA lick kernel.** Restrict the lick-kernel fit to ITI licks (drop go cue → outcome) so that cue DA cannot load onto
   licks?
5. **Basis for DA.** Use log-spaced or more cosines (e.g. 16–20) to resolve the dip at +0.25 s? The NE answers do not
   depend on it.

## Choices I made

- **Refit null:**
  - 100 circular shifts per session, offsets uniform in [30 s, length − 30 s];
  - the same offsets for every site and variant of a session;
  - ME and lick rate shifted together in the lick variant;
  - two-sided p from the pooled mouse mean, with a minimum of 0.02 at 100 shifts.

  Alternative: more shifts (1,000) for smaller p. It would only lower the floor.
- **Added a fixed-kernel null.** You did not ask for it. I added it because the refit null is degenerate. The
  alternative is a trial-shuffle null (open question 1). This matters for how the NE RPE | unrewarded drop is described.
- **The change is computed as the prediction's term.** This is exact by linearity (verified against step 1 to 1e-14), so
  the residual's terms are not refit per shift. Doesn't matter.
- **Kernels are now fit only on the 251 sessions with RPE rows** (step 1 also fit the 7 `poor_model_fit` sessions). The
  R² means move by < 0.005. RPE results are identical.
- **Basis: 12 linearly spaced raised cosines**, centres −1…+3 s, half-width 0.364 s (support −1.35…+3.35 s). The
  alternative is log-spaced bumps (denser near 0). Doesn't matter for NE. It matters for the DA kernel's shape, not for
  the DA RPE terms.
- **Cosine variants need valid lags out to ±0.35 s more at the session ends.** That costs 1.2 ITI minutes in total.
  Doesn't matter.
- **Side check: site rule re-applied** on sessions with both cameras usable (≥ 5 per site). All three cameras are compared
  on identical rows. The alternative is the side camera on every session with side ME, including the 7 without bottom ME;
  those are not in the cached records, and adding them would make the comparison with bottom unmatched. Small.
- **Whisker pad:** `SideCameraRight:whiskerpad_box` from the same ME asset, on the same `floor_sd` scale. No alternative
  considered.
- **Non-outcome samples:** every valid sample except [outcome, outcome + 3 s) of responded trials (auto-water trials
  included), so go cue → outcome, ITI licks and no-response trials are in the fit. The alternative is to drop go cue →
  outcome as well. This likely matters for DA's lick kernel; little for NE.
- **Lick regressor:**
  - lick rate (licks/s) in 50 ms bins, both spouts;
  - a 40 ms refractory filter of my own: a lick is kept if ≥ 40 ms after the last kept lick, without S-4 v2's rule that
    always keeps the choice lick, because that function is not on this branch;
  - the same cosine basis as ME.

  The alternative is separate left / right or bout-onset regressors. Small for NE, possibly larger for DA.
- **Added an ME-only non-outcome control.** It shows how much of the lick variant's effect is the wider fit set and how
  much is the lick kernel. No alternative needed.
- **Ridge 1e-3 on the normal equations** for every variant, as step 1. The scale differs for cosine and lick columns, but
  1e-3 is negligible against their Gram entries. Unlikely to matter.
- **Transfer metrics** on the outcome period 0–2 s of kept trials, intersected with each variant's valid mask, as step 1.
  Doesn't matter.
