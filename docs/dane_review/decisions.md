# Decisions still open (review of 2026-12-17)

One line per item: what it is, my recommendation, and what changes if you take it. Details and numbers are in
`ledger.md` under the same ID. Answer per item ("ok", "no", or your own rule). Items marked *rerun* change stored
results and go into the fix batch on `remote/dane-r-review-fixes`. Items marked *text* only change wording.

## Answers (Matt 2026-12-21)

Applied on `remote/dane-r-review-fixes` and rerun (rerun 3, `docs/dane_reorg/compare_review_fixes_rerun3_summary.md`).

- **FIG6E-iii (Fig 6e first trial):** option (iii): the grid starts 30 s before the first go cue; photometry is
  missing before its first stored row; one shared setting in the record loader (`fip_sessions.GRID_LEAD_S`).
- **FIG2D-L (Decision 1):** one step only for any lick rate. A symmetric Gaussian is fine for a zero-lag r (Fig 2d:
  SD 0.1 s at the kept lick times); fits and plotted rates keep the unsmoothed L-1 rate. Lick peak-lag rows leave the
  Fig 2d panel and the headline table. Event-aligned lick-rate curves are histograms of lick times relative to the
  event, with a bin edge on the event and no smoothing.
- **AW-1 (Decision 3, auto water):** "this is all handled appropriately. i don't think we can penalize our analysis
  simply because the model didnt use the autowater in model fitting." Nothing changes; the Su ΔL default stays earned.
- **BAND-2 (slow band):** main bands 30 s–2 min to 0.5–2 s with the plain band-pass filter (edge samples removed) and
  the session shift null; the 2–10 min band is a mouse-level supplement only (filter and multitaper side by side, the
  multitaper as a control for the filter's edge dependence).
- **Window coverage:** the 90 % rule stays.

## Answers (Matt 2026-12-18)

All items are decided. **Fixes are held** until they are coordinated with the figure changes in progress elsewhere
(Matt 2026-12-18); nothing in `code/dane` has changed for them yet.

- **FIGS-1:** the Su et al. comparison is exploratory for now; it moves to a code folder for exploratory analyses
  (not a stage). One panel folder for every figure.
- **L-1:** one lick rate everywhere (I-9's: 40 ms refractory, per 50 ms bin). Any smoothing must be causal (no
  acausal filter, nothing leaking backwards in time).
- **FIG3-1:** session median (see its row).
- **F-1, M-1:** ok: gaps > 1 s (FIP) and bins without video (ME) become missing, and missing samples are removed from
  fits and scores (not set to 0 by `nan_to_num`).
- **T-2:** keep `data_A` with its p values; the text says it is chosen on these data.
- **Imputation audit (asked):** done 2026-12-18, ledger IMP-1 to IMP-6. Rule applied: no value is invented where no
  data exist; missing samples are removed from fits and scores.
- **Every other item:** as recommended.

## Figures (text and one stale table)

| ID | Recommendation | Changes |
|---|---|---|
| FIG1-1 | Add the matched still-time column to Fig 1b–d (it is stored) | figure only; DA's ITI movement response then reads +0.04 over still, not +0.09 |
| FIG2-1 | Say "outside lick bouts DA–NE coupling is weak and its sign differs by mouse", not "absent" | text |
| FIG3-1 | **Decided (Matt 2026-12-18): session median per site for every measure of the stage 3 fit-set summary (`fitset_mouse`, `kernel_fit_sets`); no caption note.** Preview: NE clean-set R² 0.19 (7/9, p 0.16) → 0.33 (9/9, p 0.004); nothing else changes. The poor fit of 818586's two sessions is a to-do (plan §7, item 11) | stage 3 summary + Fig 3e (*rerun* of the summary only) |
| FIG3-2 | "Predicts most of NE"; name NE's early excess (+0.11 at 0–2 s) | text |
| FIG5-1 | "Past rewards and the licking that consumes them" | text |
| FIG6-1 | "Movement accounts for a fifth to a third of the rewarded slope; the unrewarded slope depends on the baseline" | text |
| FIGS-1 | Move the Su et al. comparison into stage 4 supp with a results section (or mark it exploratory); one panel folder for every figure | code move, no result change |
| FIG6-2 | Rerun `panel_6c.py` (a copy, no computation) and redraw Fig 6; point Fig 6b at `outcome_coding/supp/rachel_*` | figure (stale lick trace) |

## Data and inclusion rules (*rerun*)

| ID | Recommendation | Changes |
|---|---|---|
| F-1 | Mark FIP timestamp gaps > 1 s as missing instead of a straight line | 3 sessions; 13 stage-6 trials drop; stages 2–3 lose those minutes |
| M-1 | Mark ME bins without video as missing instead of the session mean | 1 session, first 150 s (~18 trials) |
| P-1 | Keep both thresholds (site 5 sessions, pair 3) but state them in the methods | none (text) |
| P-2 | One site rule for every stage; I'd use `need_me=False` for signal-only analyses and `need_me=True` only where ME enters | stages 1–4 NE gains 815334 in non-ME sections (PL 12 sites / 10 mice) |
| H-1 / TM-1 | One auto-water rule: water delivered counts as reward in reward history and in the task model's outcome events | 1,161 trials (0.8 %); history kernels (stage 4), stage 3 FIR outcome kernels |
| L-1 | One lick rate everywhere: I-9's (40 ms refractory, per 50 ms bin); correlations in stage 2 may keep a 0.1 s smoothing as a stated choice | stages 1–2 lick results |
| T-2 | Drop the data-driven window `data_A` from stage 4's sensitivity set (it is chosen on the same data) | one sensitivity column |
| SW-1 | NaN where the switch history is unknown (first 2–3 responses of a session) | ≤ 2 trials per session, I-9 switch-back rows only |

## Small code items (tier A, no result change)

| ID | Recommendation |
|---|---|
| C-1 | Delete the unused `config.channels_in` |
| G-1 | Raise on a channel missing from `REGION_MAP` instead of warning |
| F-3 | Put the module constants and the video-screen file in the cache keys (forces one cache rebuild) |
