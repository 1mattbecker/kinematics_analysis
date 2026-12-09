# M-9 `iti_kernel_prediction`, step 1: ITI movement kernel, transfer to the outcome period, RPE on the residual

_2026-12-09, branch `remote/dane-m9-iti-kernel`. Code: `code/dane/analysis/iti_kernel_prediction.py`,
`code/dane/fig/fig_iti_kernel_prediction.py`. Outputs: `/root/capsule/scratch/dane/m9/` (tables, `run.log`, `counts.csv`),
figures in `/root/capsule/scratch/dane/m9/figures/`. Run time is about 4 min on 12 workers, plus about 1 min for the figures._

**Question (D.4, second item).** Fit an ME-to-signal kernel on inter-trial movement only and use it to predict DA and NE
in the outcome period. If movement explains the outcome-period RPE coding, the prediction should carry the RPE
terms and the residual should lose them.

## Setup

- **Inputs.** Signals are the z-scored dF/F on S-4's grid (stored rows, 20 Hz, low-passed at 3 Hz zero-phase upstream).
  ME is the bottom camera whole frame on the `floor_sd` scale. ME onsets come from the shared onset rule: 100 Hz, z > 2.5,
  0.5 s refractory.
- **ITI (proposed).** For each trial the ITI runs from the outcome + 3 s (go cue + 3 s on trials without a response) to the
  next go cue − 0.5 s. I then remove every sample that has a lick in [t − 2 s, t + 0.5 s]. I also drop samples whose ME lags
  run off the grid (the first 3 s and last 1 s of the session).
  - Why 3 s: M-7's NE and DA outcome responses are over by about 2–3 s.
  - Why −0.5 s before the go cue: with the 3 Hz low-pass, the cue response leaks less than ~0.3 s backwards.
  - Why exclude licks: DA follows licking, so lick responses must stay out of the fit.
- **ITI onsets.** An ME onset counts as an ITI onset if it lies inside the ITI span and has no lick and no go cue within
  −1…+2 s of it. **Task onsets** lie between the go cue and the outcome + 3 s; licks are allowed.
- **Kernel.** For each site × session, `z ~ 1 + ME at lags −1…+3 s` (81 lags at 50 ms). The fit uses ITI samples only,
  with M-3's ridge (1e-3 on the normal equations).
  - **Held-out R² in the ITI:** 5 contiguous blocks of ITI samples.
  - **Transfer R²:** the full-ITI kernel's prediction on the outcome period (outcome to + 2 s, cut at the next go cue,
    kept trials), with R² around the outcome-period mean. Two companions:
    - **Shape r²:** the squared correlation, which ignores level.
    - **Offset:** mean(observed − predicted).
  - **Reference:** a kernel fit on the outcome period itself, held out by 5 blocks of trials.
- **RPE part.** The ITI kernel's prediction over the whole session is subtracted from the signal. Window values are then
  built exactly as S-4 builds them: window mean from the outcome, cut at the next go cue, minus the pre-cue baseline −1…0 s.
  - **Check:** my raw values equal the S-4 table's `<window>_bs` on all 242,511 rows (max difference 0).
  - **Terms:** `fit_rpe_terms` with nuisance `rt` and `trial_frac`, per site × session → site → mouse, Wilcoxon over mice,
    as M-7 step 2. Trials are M-7's (`rpe_coding.site_trials`).
  - **Four versions:** raw; raw with the `ME_bottom` window value as a covariate (M-7's covariate version); residual;
    prediction.
- **S-4 table version.** I read only trial flags, `RPE_earned`, `rt` and window values from `scratch/dane/s4/trial_table/`,
  no lick columns. These columns are the same in S-4 v1 and v2.

## n at every filter

| step | sessions | mice | sites | notes |
|---|---|---|---|---|
| session table (DANE_bilateral) | 296 | 15 | | |
| with usable bottom-camera ME | 258 | 15 | | |
| site rule with ME (≥ 5 ME sessions) | 258 | 15 | 36: PL 10 (9 mice), latNAcc 24 (15), medNAcc 2 (2) | dropped 809487 PL(R) (1 session), 809491 latNAcc(L) (2), 815334 PL(L) and PL(R) (4 each) |
| kernel fits (site × session) | 258 | 15 | 557: PL 111 (106 sessions), latNAcc 392 (258), medNAcc 54 | every used session read |
| trials in these sessions | | | | 125,439 (S-4 rows for these sessions) |
| ITI span (before lick exclusion) | 258 | | | 11,248 min total; per session median 43 min |
| ITI, lick-free (the fit) | 258 | | | **7,191 min** (64 % of the span); per session median 28.9 min (3.8–41.0) |
| task period (go cue → outcome + 3 s) | | | | 6,226 min |
| ME onsets (all / inside ITI span / clean ITI / task) | | | | 72,379 / 25,046 / **9,737** / 43,848 |
| clean ITI onsets per session | | | | median 24 (0–243); 5 sessions have none, 55 have < 10 |
| RPE part: site × session × trial rows | 258 | 15 | 36 | 271,706 → responded 253,541 → kept 249,282 (−2,196 auto water, −2,063 trial after) |
| − `poor_model_fit` (7 of the 10 flagged sessions are in this set) | 251 | 15 | | −6,034 rows → 243,248. All 7 have no `RPE_earned` in this asset, so the RPE filter would drop them anyway (the "before" row in `counts.csv` reads the same for that reason) |
| − missing / flat RPE | 251 | | | 0 / 0 |
| − baseline or any of the 4 windows not finite | 251 | 15 | | → **242,511 rows**; PL 105 sessions / 10 sites / 9 mice, latNAcc 251 / 24 / 15, medNAcc 53 / 2 / 2 |

Per mouse (`iti_counts_mice.csv`):

- Lick-free ITI ranges from 175 min (816214, 5 sessions) to 902 min (818585).
- Clean ITI onsets range from 122 (813929) to 1,554 (809491).
- The onset rate per lick-free ITI minute ranges from 0.3 (813929) to 3.8 (809487).

## Results

### 1. Raw: ME onsets in the ITI vs the task period (`m9_1_iti_onsets.png`)

- **ME.** The ME transient has the same peak size in both periods (3.7 SD above p1). It decays faster in the ITI: by +1 s it
  is back to ~1.3 in the ITI but ~1.8 in the task period, because licking follows the task onsets.
- **NE (PL, 9 mice).** NE follows an ITI onset almost as it follows a task onset. The peak is ~1.2 z at about +0.15 s in
  both. After the ITI onset NE returns to baseline sooner (≈ 0 by 1.5 s, against ≈ 0.2 at 1 s in the task period). So
  NE's movement response does not need a task event or a lick.
- **DA (latNAc, 15 mice).** At task onsets DA has a large peak (~0.8 z at 0 s, the cue / lick response). At ITI onsets it
  has none. Instead DA has a small biphasic shape: a dip of −0.1 z below the pre-onset level at ~+0.3 s, then a rise of
  ~+0.15 z at ~0.8 s. This matches M-14 (dip ~+0.15, peak ~+0.6 s outside licking and cues).

*Alternative:* ITI onsets are selected to have no lick or cue nearby, so they are smaller-consequence movements (grooming,
postural). The ITI/task difference in DA could reflect what the movement is, not where in the trial it happens.

### 2. Kernel fit on the ITI and its transfer (`m9_2_kernel_r2.png`, `kernel_fits_summary.csv`)

**ITI kernels** (mouse mean):

- **NE:** one positive lobe peaking at about +0.1 s (2.5 z per SD·s), a small negative tail at 1–1.5 s, and a spike at the
  last lag (+3 s).
- **DA:** a dip at +0.15–0.2 s, a positive lobe at +0.6 s, and a small lead at −0.05 s (not readable at 3 Hz).
- **The spike at +3 s** is an edge artefact: the last lag absorbs slower ME history beyond the span.

R², mean over mice (all p by Wilcoxon over mice):

| | NE, PL (9 mice) | DA, latNAc (15 mice) |
|---|---|---|
| ITI, in sample | 0.32 | 0.10 |
| **ITI, held out (5 blocks)** | **0.30** (9/9 > 0) | **0.06** (14/15 > 0) |
| **outcome period, ITI kernel** | **0.21** (9/9 > 0) | **−0.24** (0/15 > 0) |
| outcome period, ITI kernel, shape r² | 0.37 | 0.07 |
| outcome period, offset (observed − predicted, z) | −0.28 (1/9 > 0) | +0.64 (15/15 > 0) |
| outcome period, own kernel held out (reference) | 0.38 | 0.35 |

**NE.** The ITI kernel transfers.

- It explains 21 % of outcome-period NE variance. That is about 55 % of what a kernel fit on the outcome period itself
  reaches (0.38).
- Its shape correlation there (r² 0.37) is as good as the outcome kernel's. What loses R² is level: the ITI kernel
  **over-predicts** NE in the outcome period by 0.28 z, because ME is high during consumption licking.

**DA.** The ITI kernel explains little of DA even in the ITI (6 %) and does not transfer (R² < 0). The DA outcome response
(+0.64 z above the prediction) is not a movement response of the ITI kind. The outcome-fit kernel (0.35) gets its R² by
absorbing the reward response through ME's correlation with licking.

*Alternatives:*

- The gain from ME to NE may differ by context (lower during licking, saturation at high ME), and that alone would produce
  the negative offset.
- ME in the outcome period mixes licking (jaw/tongue) with body movement, which may drive NE differently.
- For DA, the ITI R² is low partly because ITI DA has its own spontaneous transients unrelated to ME (visible in
  `m9_4_example.png`).

### 3. RPE terms on raw, residual and prediction (`m9_3_rpe_terms.png`, `rpe_summary.csv`)

The table shows NE, PL (9 mice). Cells are mean over mice (Wilcoxon p; mice > 0).

| term | window | raw | raw + ME covariate (M-7) | **residual (ITI kernel)** | ITI-kernel prediction |
|---|---|---|---|---|---|
| reward | early 0–0.5 | −0.066 (0.25) | −0.142 (0.074) | 0.019 (1.0) | −0.085 (0.16) |
| reward | late 0.5–2 | 0.243 (0.008; 8/9) | −0.352 (0.008) | **−0.529 (0.008; 1/9)** | 0.772 (0.004; 9/9) |
| reward | full 0–2 | 0.165 (0.012) | −0.305 (0.008) | −0.392 (0.008) | 0.558 (0.004) |
| reward | Rachel 0.33–1 | 0.254 (0.020) | −0.210 (0.020) | −0.267 (0.012) | 0.522 (0.008) |
| RPE \| rewarded | early | 0.254 (0.008; 8/9) | 0.123 (0.074) | **0.037 (0.36; 6/9)** | 0.216 (0.004; 9/9) |
| RPE \| rewarded | late | 0.359 (0.004; 9/9) | 0.270 (0.008) | **0.265 (0.008; 8/9)** | 0.093 (0.13) |
| RPE \| rewarded | full | 0.332 (0.004; 9/9) | 0.230 (0.008) | **0.208 (0.008; 8/9)** | 0.124 (0.027) |
| RPE \| rewarded | Rachel | 0.316 (0.004; 9/9) | 0.239 (0.008) | **0.159 (0.012; 8/9)** | 0.157 (0.020) |
| RPE \| unrewarded | early | 0.129 (0.074) | 0.043 (0.82) | −0.025 (0.13) | 0.155 (0.020) |
| RPE \| unrewarded | late | 0.193 (0.020; 7/9) | 0.040 (0.43) | **0.050 (0.30; 5/9)** | 0.143 (0.012) |
| RPE \| unrewarded | full | 0.177 (0.012; 8/9) | 0.039 (0.50) | **0.031 (0.43; 5/9)** | 0.146 (0.008) |
| RPE \| unrewarded | Rachel | 0.131 (0.027) | 0.037 (0.91) | 0.028 (0.82) | 0.104 (0.13) |

**NE.**

- **RPE | unrewarded is carried by the movement prediction.**
  - The ITI-kernel prediction alone has an RPE | unrewarded slope of 0.10–0.16, about 80 % of the raw slope.
  - On the residual the slope is 0.03–0.05 (n.s., 5/9 mice).
  - This is the same answer as M-7's ME covariate, now from a kernel that never saw an outcome.
- **RPE | rewarded survives in the late and full windows:**
  - residual 0.21–0.27 (p 0.008, 8/9), about 70 % of the raw slope;
  - the prediction takes 0.09–0.12.
- **Early window:** the residual RPE | rewarded is 0.04 (n.s.). The early raw slope (0.25) is almost all in the prediction
  (0.22): the early reward-period ME scales with RPE, and NE follows ME within ~0.1 s.
- **The reward term flips negative on the residual** (late −0.53, 1/9 mice > 0). The ITI kernel predicts much more NE after
  rewards than there is. This is the over-prediction in section 2: ME during drinking is large but drives NE less per unit
  than ITI movement.
  - The residual is therefore not "NE without movement" in rewarded trials. It is NE minus an over-estimate, so the reward
    term on the residual should not be read as a negative reward response.
  - The over-estimate also scales with ME, so it can shift the RPE | rewarded slope too. Within rewarded trials, ME rises
    with RPE (M-7: ME RPE | rewarded > 0), so the residual slope is if anything biased down.

**DA (latNAc, 15 mice).**

- Nothing changes. The prediction carries ≤ 0.05 of any term.
- Residual vs raw, full window:
  - reward 0.97 vs 1.00;
  - RPE | unrewarded 0.35 vs 0.38 (15/15 both);
  - RPE | rewarded 0.10 (p 0.25) vs 0.13 (p 0.17); it stays split across mice as in M-7.
- The ITI-kernel prediction has small RPE slopes that are significant (+0.03–0.05, 13–15/15 mice) but tiny.

medNAcc (2 mice) is in `rpe_summary.csv`; its smallest possible p is 0.5.

*Alternatives:*

- **NE RPE | unrewarded.** An arousal state could drive both ME and NE after an unexpected omission. Movement need not
  cause NE: a kernel fit on ITI co-fluctuation cannot tell "ME drives NE" from "a shared cause drives both".
- **NE RPE | rewarded surviving.** Lick-related NE that the ME kernel cannot see could produce it. M-7 step 3a found that
  lick covariates raise every RPE slope, so licks would add to the slope, not explain it away. The over-prediction bias
  above is a second candidate.
- **NE early-window RPE | rewarded moving into the prediction.** Part of it may sit before the outcome (M-10 step 2), in
  the ME just before the choice lick, which the kernel's −1 s lead also reaches.

## Open design questions for Matt

1. **ITI definition.** Options:
   - the one used here: outcome + 3 s to the next cue − 0.5 s, with no lick in [t − 2, t + 0.5];
   - after the end of the post-outcome lick bout + 1 s, which keeps more time early in the ITI;
   - a shorter post-outcome gap (+2 s).

   About 36 % of the ITI span is lost to the lick exclusion, mostly from spontaneous ITI licking.
2. **Lags.** −1…+3 s (as asked) gives the end-lag artefact at +3 s. Two options: +4 s as in M-3, or a smooth basis (raised
   cosines) so the last lag does not absorb slow drift.
3. **Which ME trace.** I used the bottom camera whole frame. The side camera or the whisker pad might transfer with less
   consumption-licking contamination. That could reduce NE's over-prediction in the outcome period.
4. **Licks in or out.** With lick-free ITI samples, a lick-rate regressor is near zero in the fit and cannot be estimated.
   One alternative is to fit ME + lick kernels on all non-outcome samples (ITI including spontaneous licks), so that lick
   and ME effects separate before transfer.
5. **Gain change.** Should the residual allow one free outcome-period gain on the prediction (scale only, fit within
   outcome without RPE)? That would remove the over-prediction and test RPE on what the movement shape cannot explain. It
   gives the kernel one parameter fit in the outcome period.

## Choices I made

- **ITI start: outcome + 3 s** (go cue + 3 s on no-response trials). The alternative is the end of the lick bout + 1 s.
  This likely matters a little for ITI time, little for the kernel.
- **ITI end: next go cue − 0.5 s.** The alternative is −1 s. Unlikely to matter at 3 Hz.
- **Lick exclusion: [t − 2, t + 0.5].** The alternatives are a shorter post-lick margin, or keeping licks and adding a lick
  regressor. This could matter for DA, which follows licks; little for NE.
- **ITI onsets: no lick or go cue in −1…+2 s.** Stricter would be −2…+3. It changes n, not the shapes.
- **Task-period onsets: go cue to outcome + 3 s, licks allowed.** The alternative is to exclude licks too (few onsets would
  be left). This is a description only.
- **Kernel: M-3's ridge 1e-3, 50 ms lags, no basis.** The kernel is noisy at the edges, and the last lag absorbs slow drift.
  It could matter for the transfer level; probably not for the RPE contrast.
- **Held-out R² by 5 contiguous blocks of ITI samples**, with R² around the pooled held-out mean. The alternative is
  per-block means, which would ignore slow drift. Small.
- **Outcome period for the transfer R²: 0–2 s, kept trials.** The alternative is the full set of S-4 windows. Small.
- **Prediction includes the intercept** fit on the ITI. Window values are baseline-subtracted, so the intercept cancels for
  the RPE terms.
- **Residual window values are baseline-subtracted with the residual's own pre-cue mean**, like the raw ones. The
  alternative is the raw baseline. The pre-cue baseline period is often inside the ITI, where the prediction fits, so the
  choice matters little.
- **Units and tests: session → site → mouse, Wilcoxon over mice, nuisance `rt` and `trial_frac`, trials as M-7 step 2**
  (kept, `poor_model_fit` out, all four windows finite). The alternative is per-window trial sets; it hardly matters.
- **Comparison with M-7: its covariate version recomputed here on the same rows**; the raw and covariate numbers equal M-7
  step 2's table. No alternative needed.
- **No null for the residual-vs-raw change** (e.g. a kernel fit on circularly shifted ME). It is needed before calling the
  NE RPE | unrewarded drop "movement". It likely matters for how strong the claim is, not for its sign.
