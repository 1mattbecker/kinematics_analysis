# M-12 leftovers: seconds vs trials, response size by previous outcome, licks and ME in the impulse model

_Branch `remote/dane-m12-leftovers`, 2026-12-09. The three open items of `m12_precue_state.md` ("Open" 1–3), in that order.
Scripts in `docs/dane_ports/`: `m12_leftovers_cache.py` (per-session events, S-4 v2 licks, bottom ME),
`m12_leftovers_common.py` (helpers), `m12_seconds_vs_trials.py`, `m12_response_by_prev.py`, `m12_impulse_events.py`.
Outputs in `/root/capsule/scratch/dane/m12/leftovers/` (one folder per item, plus `*_stdout.txt`)._

**Short answer.**
1. **Pre-cue DA decays in seconds, not trials.** At a fixed time since the last reward, the number of trials since it
   does not matter (−0.002 z per trial, p 0.49). At a fixed number of trials, time matters strongly (−0.28 z per log s,
   15/15 mice). Held out, the seconds kernel beats the trials kernel in 15/15 mice (R² 0.191 vs 0.139), and a trials
   kernel adds nothing to a free-shape seconds kernel. **For log RT the raw pattern is the same** (time matters at fixed
   trials, trials do not at fixed time), but held out the two forms tie (0.083 vs 0.078, 10/15 mice, p 0.12).
2. **The DA outcome response does depend on the previous outcome, and not just through the baseline.** After a reward,
   the response 0–0.5 s after the outcome is larger, beyond the model's tail, by +0.10 to +0.14 z. The later dip
   on unrewarded trials (0.5–2 s) is deeper by −0.14 z. The reward response itself at 0.5–2 s does not change
   (−0.02, p 0.56). So a larger reward response does not explain the larger "R after R" tail.
   **NE (PL):** the reward response is smaller after a previous reward, by −0.10 to −0.15 z (0–1/10 mice positive).
   There is no NE baseline tail to account for this.
3. **Licks take the fast part of the reward kernel, not the slow part.** Adding a lick kernel raises held-out R² by
   +0.025 (15/15) and cuts the reward kernel at 5–10 s from 0.29 to 0.12 z (−58%, 15/15). The 15–50 s part is
   unchanged (0.060 → 0.054, p 0.23). Licks that come with no reward have the same per-lick kernel as licks after a
   reward. ME adds a similar amount of R² (+0.024) but barely changes the reward kernel. Licks + ME together add +0.047.

---

## Data and n (all items)

Asset `DANE_bilateral`, site rule per signal (M-12). S-4 version 2 table (`/scratch/dane/s4/trial_table`, 40 ms
refractory). **poor_model_fit:** no item uses Q or RPE, so nothing is dropped. The 10 flagged sessions (8 mice) stay
in, as they do in M-12's default.

| item | step | rows | sessions | mice | site-sessions / sites |
|---|---|---|---|---|---|
| 1, 3 | site-trials in M-12 `site_trials.parquet` (all regions) | 320,656 | 296 | 15 | |
| 1, 3 | DA lateral NAc with a pre-cue level | 217,203 | 296 | 15 | 454 site-sessions |
| 1 | of these, no reward in the last 600 s / 80 events (raw cells only; model rows kept) | 1,657 | | | |
| 1 | trials in M-12 `trials.parquet` | 143,839 | 296 | 15 | |
| 1 | M-12 included, with a lick RT | 131,561 | 296 | 15 | |
| 1 | of these, no reward in the last 600 s (raw only) | 798 | | | |
| 2 | S-4 signal rows, latNAcc DA / PL NE | 219,807 / 70,900 | 296 / 132 | 15 / 10 | 25 / 13 sites |
| 2 | sites kept by M-12's site rule | 218,506 / 70,491 | 296 / 132 | 15 / 10 | 24 / 12 |
| 2 | kept (responded, no auto water, not after it) | 200,894 / 63,892 | 296 / 132 | 15 / 10 | 24 / 12 |
| 2 | previous trial responded and not auto water | 193,707 / 61,035 | 296 / 132 | 15 / 10 | 24 / 12 |
| 2 | DA: current R prev R / R prev U / U prev R / U prev U | 51,365 / 39,304 / 41,603 / 61,435 | | 15 | |
| 2 | NE: same | 16,333 / 12,378 / 13,271 / 19,053 | | 10 | |
| 3 | DA site-trials in sessions with usable bottom-camera ME | 187,680 | 258 | 15 | 392 |
| 3 | licks (S-4 v2: 1,213,122 raw → 1,193,153 after 40 ms; matches S-4's `licks.csv` per session) / after a reward, before the next cue | 1,193,153 / 902,381 | 296 | | |
| 3 | site-trials with ≥ 1 lick inside the pre-cue window | 682 | | | |

The CV scheme is the same as in M-12's impulse model throughout: 5 folds by session within mouse, with the impulse
model's fold assignment. Within site-session (DA) or session (RT), means are removed and a linear trial trend is
fitted. Tests are Wilcoxon over the 15 mice (10 for NE).

---

## 1. Seconds vs trials (`seconds_vs_trials/`)

**Question.** Does a reward's effect on pre-cue DA and on log RT decay with the seconds since it (a response decaying)
or with the trials since it (a value update)? The ITI varies, so the two can be separated.

**Raw** (fig1_raw, fig4_raw_vs_models). For each trial: the seconds and the trials since the most recent reward.
Pre-cue DA within site-session, mean over mice:

| s since last reward | 1 trial back | 2 | 3 | 4 | 5 | 6+ |
|---|---|---|---|---|---|---|
| 9–12 | +0.027 | +0.030 | | | | |
| 12–16 | −0.027 | −0.030 | | | | |
| 16–22 | −0.081 | −0.093 | −0.084 | | | |
| 22–30 | −0.109 | −0.126 | −0.141 | −0.130 | | |
| 30–45 | −0.110 | −0.145 | −0.162 | −0.171 | −0.169 | −0.166 |

Within each row (fixed time), DA hardly changes with trials back. Down each column (fixed trials), it falls with time.
Log RT shows the same: within session it slows from −0.10 at 5–7 s to +0.15 at 45–70 s, with little change across
trials at fixed time.

Per mouse slopes. The "fixed time" slope uses s-bin dummies plus trials back. The "fixed trials" slope uses n dummies
plus log s:

| | observed | mice < 0 | p | seconds model, held out | trials model, held out |
|---|---|---|---|---|---|
| DA per trial back, fixed time | −0.002 | 10/15 | 0.49 | −0.006 | **−0.087** |
| DA per log s, fixed trials | **−0.283** | 15/15 | 6e-5 | −0.278 | +0.010 |
| log RT per trial back, fixed time | +0.006 | 5/15 | 0.39 | −0.003 | **+0.048** |
| log RT per log s, fixed trials | **+0.101** | 0/15 | 6e-5 | +0.115 | −0.002 |

The seconds model reproduces both raw slopes for DA and RT. The trials model predicts a trials-back effect that is not
in the data, and no time effect.

**Models.** Summed outcome kernels R / U / N, in two forms:
- **seconds:** lag from the outcome to go cue − 0.5 s, horizon 300 s. Free shape: 16 tent knots, 5–300 s. Also one
  exponential with a shared τ.
- **trials:** trials back, horizon 40. Free shape: 13 knots, 1–40. Also one exponential in n − 1 with a shared τ.
- **both:** the two blocks together. For the exponentials, a 2-D τ grid.

| held-out R² (mean of 15) | trend only | 1 exp s | 1 exp trials | 1 exp both | free s | free trials | free both |
|---|---|---|---|---|---|---|---|
| pre-cue DA | 0.024 | 0.183 | 0.140 | 0.197 | 0.191 | 0.139 | 0.191 |
| log RT | 0.003 | 0.090 | 0.084 | 0.092 | 0.083 | 0.078 | 0.079 |

| comparison | DA gain | mice > 0 | p | RT gain | mice > 0 | p |
|---|---|---|---|---|---|---|
| free s − free trials | +0.052 | 15/15 | 6e-5 | +0.005 | 10/15 | 0.12 |
| 1 exp s − 1 exp trials | +0.043 | 15/15 | 6e-5 | +0.006 | 10/15 | 0.08 |
| free both − free s (trials added) | −0.001 | 9/15 | 0.98 | −0.004 | 4/15 | 0.08 |
| free both − free trials (seconds added) | +0.052 | 14/15 | 1e-4 | +0.001 | 8/15 | 0.60 |
| 1 exp both − 1 exp s | +0.014 | 15/15 | 6e-5 | +0.001 | 10/15 | 0.45 |
| 1 exp both − 1 exp trials | +0.057 | 15/15 | 6e-5 | +0.008 | 13/15 | 9e-4 |

Exponential fits (median over mice):
- **DA, seconds:** τ 11.9 s, reward amplitude 0.64.
- **DA, trials:** τ 2.5 trials.
- **DA, combined:** the seconds part (τ 7.3 s) carries 4× the predicted variance of the trials part (0.026 vs 0.006).
  The trials part only matters while the seconds kernel is forced to one exponential; with a free seconds shape the
  trials part adds nothing.
- **RT, seconds:** τ 19.6 s.
- **RT, trials:** τ 2.0 trials.
- **RT, combined:** the trials part carries more predicted variance (0.008 vs 0.004), but adding either part to the
  other gains ≤ 0.008.

Kernels: fig3_kernels. In the trials form each trial back holds exactly one event, so only the differences between
outcome types are identified. The trials kernels are therefore drawn minus the unrewarded kernel. With both forms in
the model, the RT trials part keeps a reward effect at 1 trial back (−0.08 log RT relative to unrewarded).

**Result.**
- **DA:** the reward kernel is set in seconds. Time since the reward predicts pre-cue DA, and the number of trials
  since it adds nothing at fixed time. This favours "a response decaying" over "a per-trial value update" for pre-cue
  DA.
- **RT:** the raw dissociation points the same way. Held-out fit cannot separate the two forms, and the combined fit
  keeps an extra previous-trial reward effect. RT carries both a seconds-scale decay and a last-trial effect. This
  fits M-12's earlier finding that RT's reward benefit outlasts the DA tail.

**Alternative explanation.**
- **DA:** a long gap at fixed trials back also means disengagement. A falling level could be elapsed time itself (for
  example arousal decaying), not the reward response. The unrewarded kernel in seconds is ~0 after 10 s, so a general
  time effect would have to be reward-specific to explain the R kernel.
- **RT:** RT slows with any long gap. The no-response and unrewarded kernels in seconds take part of that up, so the
  "seconds" win in the raw RT slope may be engagement, not reward decay.

## 2. Response size by previous outcome (`response_by_prev/`)

**Question.** Does the outcome response (S-4 windows; raw and baseline-subtracted) depend on the previous trial's
outcome? Is that just the pre-cue tail, or beyond it?

**Raw** (fig1_prev_diff, fig2_cells). prev R − prev U per site-session (≥ 5 trials per cell), then site, then mouse.

| DA lateral NAc, 15 mice | cur R raw | cur R `_bs` | cur R − model tail | cur U raw | cur U `_bs` | cur U − model tail |
|---|---|---|---|---|---|---|
| pre-cue level (for reference) | +0.265 (15/15) | | | +0.256 (15/15) | | |
| model tail at the cue / at the window | +0.262 / ~+0.22 | | | +0.269 / ~+0.22 | | |
| early 0–0.5 | +0.345 (15/15) | +0.080 (8/15, p 0.30) | **+0.113** (12/15, p 0.04) | +0.393 | **+0.137** (12/15, p 0.002) | **+0.155** (14/15, p 4e-4) |
| Rachel 0.33–1 | +0.138 | −0.127 (3/15, p 0.11) | −0.082 (p 0.28) | +0.135 | **−0.121** (1/15, p 3e-4) | **−0.091** (2/15, p 0.002) |
| late 0.5–2 | +0.184 | −0.081 (p 0.11) | −0.020 (6/15, p 0.56) | +0.073 | **−0.183** (0/15, p 1e-4) | **−0.138** (0/15, p 1e-4) |
| full 0–2 | +0.225 | −0.041 (p 0.25) | +0.014 (p 0.98) | +0.153 | **−0.103** (1/15) | **−0.064** (2/15, p 0.001) |
| data_A (0.25–1.1) | +0.169 | −0.096 (p 0.15) | −0.050 (p 0.36) | +0.155 | **−0.101** (1/15) | **−0.070** (2/15, p 0.008) |

| NE PL, 10 mice | cur R raw | cur R `_bs` | cur R − model tail | cur U `_bs` |
|---|---|---|---|---|
| pre-cue level | +0.064 (7/10, p 0.06) | | | +0.053 (p 0.23) |
| early 0–0.5 | −0.044 (1/10) | **−0.108** (1/10, p 0.006) | **−0.098** (1/10, p 0.01) | −0.072 (3/10, p 0.03) |
| late 0.5–2 | −0.114 (1/10) | **−0.178** (0/10, p 0.002) | **−0.150** (1/10, p 0.004) | −0.057 (p 0.19) |
| data_A (0.4–3.0) | −0.112 (0/10) | **−0.176** (0/10, p 0.002) | **−0.141** (1/10, p 0.004) | −0.074 (p 0.06) |

**Model.** The impulse model (free shape, R / U / N) is refitted per mouse on the pre-cue level and held out by
session. It predicts each trial's tail at the centre of each outcome window, from the earlier trials' outcomes
(`tail_w`). For each mouse and current outcome, within site-session, the prev R coefficient is estimated in four ways:
raw; raw − `tail_w`; raw with the measured pre-cue level as a free covariate; and `_bs`. These give the same picture
as the cell differences (`regress_summary.csv`). The free weight on the measured pre-cue level is 0.46–0.62 for
current R and 0.13–0.21 for current U, well below the 1 that `_bs` assumes.

**Result.**
- **DA, the tail accounts for most of the raw difference.** The model's tail at the window (+0.22 z after a reward)
  accounts for most of the raw prev R − prev U difference in every window from 0.33 s on.
- **What is left is outcome-specific:**
  - **Early (0–0.5 s):** about +0.1–0.15 z larger after a reward, for both current outcomes.
  - **0.5–2 s, unrewarded trials:** the dip is deeper after a reward (−0.14 z, 0/15 mice). This is the direction an
    omission after a reward (a larger negative RPE) would give.
  - **0.5–2 s, rewarded trials:** no change (−0.02, p 0.56).
- **The larger "R after R" tail (impulse model, +0.08 z at 5–12.5 s) is not a larger reward response.** Within 2 s
  the reward response after a reward is the same size once the tail is removed. The extra tail builds later, or it
  decays more slowly.
- **The S-4 standard (`_bs`) over-subtracts.** The measured pre-cue level includes noise and the tail keeps decaying
  until the window. So `_bs` makes prev-R trials look smaller than the model-corrected value does, by 0.02–0.06 z.
- **NE:** the reward response is smaller after a previous reward, raw and corrected (−0.10 to −0.15 z, 0–1/10 mice).
  This is not a baseline effect, since NE's pre-cue difference is +0.06 and n.s. It is adaptation-like, or what an
  RPE-like reward response would show.

**Alternative explanations.**
- **DA early window (0–0.5 s):** the window starts at the first lick, ~0.16 s after the go cue. With the 3 Hz
  low-pass it still contains the cue response (the unrewarded early value is ~+1 z). The "+0.1 after a reward" could
  be a larger cue response after a reward, not a larger outcome response.
- **DA late dip on unrewarded trials:** licking differs after a reward (the mouse may lick longer, expecting water),
  so it could be movement-linked rather than an RPE.
- **NE:** the previous reward changes the current trial's licking and ME, which drive PL NE (M-12 S5). A smaller NE
  response could follow from less vigorous consumption.

## 3. Licks and ME as events in the impulse model (`impulse_events/`)

**Question.** If licks (S-4 v2, 40 ms refractory) and/or bottom-camera ME (`floor_sd`) are added as their own
kernels, does the reward kernel's tail shrink, and does the held-out fit improve?

**Raw input.** Median licks from the choice to the next cue: 12 after a reward, 3 after no reward. Bout duration:
1.6 s vs 0.2 s. Of 1,193,153 licks, 902,381 (76%) fall after a rewarded outcome and before the next cue.

**Model.** The impulse model's rows and outcome kernels, plus:
- **lick:** a tent kernel on the lag from each lick (before go cue − 1 s, up to 60 s back) to the window centre, plus
  the count of licks inside the pre-cue window;
- **lick split:** the same kernel, split into licks after a reward and before the next cue vs every other lick;
- **me:** mean ME in 16 lag bins (0.5–50 s) before the window centre, plus mean ME inside the window.

Base, +lick and +lick split are fitted on all sessions; all four main models on the 258 ME sessions.

| held-out R² (mean of 15 mice) | base | +lick | +lick split | +me | +lick+me |
|---|---|---|---|---|---|
| all sessions | 0.191 | 0.216 (+0.025, 15/15, p 6e-5) | 0.215 (+0.024, 15/15) | | |
| ME sessions | 0.190 | 0.216 (+0.026, 15/15) | | 0.215 (+0.024, 15/15) | 0.238 (+0.047, 15/15) |

**Reward kernel** (fig1_kernels). Mean over mice; the change is relative to base, with mice lower and p:

| ME sessions | base | +lick | +me | +lick+me |
|---|---|---|---|---|
| at 5 s | 0.435 | 0.184 (15/15, p 1e-4) | 0.375 (13/15) | 0.186 (15/15) |
| mean 5–10 s | 0.290 | 0.123 (15/15, p 1e-4) | 0.259 (14/15, p 0.003) | 0.129 (15/15) |
| mean 15–50 s | 0.061 | 0.052 (11/15, p 0.11) | 0.071 (3/15 lower, p 0.01) | 0.056 (10/15, p 0.42) |
| one-exponential τ fitted to the kernel (median) | 6.8 s | 14.9 s | 9.9 s | 16.5 s |

All sessions, +lick split: 5–10 s 0.111, 15–50 s 0.051 (p 0.12).

**Lick and ME kernels:**
- **Per lick:** ≈ +0.025–0.03 z at 1.5–4 s, decaying by ~12 s. It is negative for licks 0.5–1 s before the window
  centre (−0.13), i.e. licking just before the cue goes with lower pre-cue DA.
- **Split:** licks after a reward and licks without a reward have nearly the same kernel. At 3 s: +0.027 vs +0.028.
  At 5 s: +0.019 vs +0.016.
- **ME:** positive at 0.5–1.5 s before the window centre (+0.04 to +0.05), ~0 from 2–15 s, slightly negative
  beyond 20 s. ME inside the window: −0.08.

**Result.**
- **The fast part of the reward tail (5–10 s) is mostly carried by licking.** About 12 licks × +0.025 z ≈ the 0.17–0.25
  z the reward kernel loses. A lick predicts the same later DA whether or not it was rewarded.
- **The slow component (15–50 s, the ~20 s part) does not change with licks or ME.** That part is not consumption
  movement.
- **ME,** as a continuous movement measure, improves the fit about as much as licks do, but mainly through movement
  just before the window. It takes little from the reward kernel. Licks and ME add separately (+0.047 together).

**Alternative explanations.**
- **Lick count may stand in for the reward response, not for movement.** Bout length scales with consumption and
  with how strongly the mouse engaged with the outcome, and M-12 found the tail scales with response size. A lick
  kernel can then absorb a reward-response-sized tail without licking driving DA.
- **The "other licks" kernel is the counter-evidence, with a caveat.** It has the same shape as the reward-lick
  kernel, which says the lick-linked part is not reward-specific. But "other licks" include post-outcome licks on
  unrewarded trials, which are themselves outcome-linked.
- **Movement before the window and pre-cue DA** may share an arousal or anticipation cause, rather than one driving
  the other.

---

## Open questions for Matt

1. **Item 3 changes the reading of the fast tail.** Does the DA–RT link (M-12 Q4) run through the lick-linked part or
   the slow reward part? Possible test: split the held-out tail into its lick and slow-reward components and fit RT
   on each, as in `m12_tail_vs_q.py`.
2. **RT:** a seconds kernel and a trials kernel predict RT equally well held out, and the combined fit keeps a
   last-trial reward effect. Should the RT side add a per-trial term (previous outcome) to the seconds kernel as the
   standard model?
3. **Item 2:** the early (0–0.5 s) DA difference likely includes the cue response. Should the response be measured
   from the choice with the cue response removed, for example by regressing on the 0–0.3 s cue response M-12 already
   has?
4. **S-4 standard `_bs`:** a model-tail-corrected response (raw − held-out tail at the window) removes the reward
   history more cleanly than subtracting the measured pre-cue level, which over-corrects. Is that worth a column in
   S-4 for M-7/M-8?
5. **NE's smaller reward response after a reward:** follow up with the trial's own ME / licks as covariates (M-8
   style), or leave it?

## Choices I made

- **Rows and events as in the impulse model:** all trials with a pre-cue level enter, with no engagement filter.
  Events are at the outcome time; no-response events are at the go cue. Alternative: M-12's included set only. This
  probably changes only the long lags.
- **Trials-back horizon 40 trials, knots 1–40** (13 knots), against 300 s and 16 knots in seconds. Alternative:
  matching parameter counts exactly. The seconds advantage for DA (+0.05 R²) is much larger than one knot's worth.
- **Trials back counts every trial,** no-response trials included. Alternative: count responded trials only. Probably
  minor (3% no-response).
- **Raw dissociation uses the most recent reward only.** Earlier rewards at the same cell differ between rows and are
  not controlled. The model comparison handles that.
- **Item 2: rewarded = `earned_reward`.** Both trials must be responded and not auto water; the previous trial's
  auto-water status comes from the S-4 flags. ≥ 5 trials per site-session cell for the cell differences.
  Alternative: no cell minimum, using regressions only. Those give the same picture (`regress_summary.csv`).
- **Item 2: the model tail at the window** is the free-shape kernel evaluated at the window centre. It assumes the
  pre-cue kernel continues unchanged through the cue and outcome responses. Alternative: the kernel averaged over the
  window. The kernel changes little within 1–2 s at 5+ s lags.
- **Item 3: the lick kernel uses licks before go cue − 1 s** (as the outcome events), up to 60 s back, knots 0.5–50 s,
  plus a count of licks inside the pre-cue window (682 site-trials have any). Alternative: lick-bout onsets/offsets
  as events. That would give fewer, more interpretable parameters.
- **Item 3: ME as a distributed lag** (bin means before the window), rather than ME onsets as events. Alternative:
  ME onsets (the shared onset rule). Missing ME bins (rare, near session edges) are set to 0 before demeaning.
- **Item 3: "reward licks"** = licks from a rewarded outcome to the next go cue; everything else is "other".
  Alternative: bout membership (0.7 s gap rule). Little difference expected, since rewarded bouts end long before the
  next cue.
- **DA lateral NAc only** for items 1 and 3. NE has no tail (M-12), and medial NAc has 2 mice. NE is included in
  item 2.
- **Tiny per-column ridge** (1e-4), as in the impulse model, for every least-squares fit.
