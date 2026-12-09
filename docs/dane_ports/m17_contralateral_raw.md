# M-17 `contralateral_control`, step 1: raw look

_2026-12-07. Script `docs/dane_ports/m17_contralateral_raw.py` (run from `code/dane`; ~10 min on 4
processes, then the tables are reused unless `--recompute`). Tables and figures:
`/root/capsule/scratch/dane/m17/`. Branch `remote/dane-m17-contralateral`._

Question: is DA–NE (and DA–ME) coupling the same when DA comes from the NAc opposite the NE
fiber? If yes, the coupling is not a same-hemisphere artifact.

## 1. Inventory (`DANE_bilateral`, bottom camera from `fa56230e`)

| step | sessions | mice |
|---|---|---|
| session table | 296 | 15 |
| latNAcc DA on both sides | 161 | 10 |
| ... and ≥ 1 PL NE fiber | 51 | 5 |
| ... units (session × NE fiber) | 57 | 5 |
| ... with usable bottom-camera ME | 39 | 5 |

Per mouse (only the 5 usable mice shown; the other 10 have DA on both sides but no NE (808054,
808057, 813929, 816883, 818580), or NE but DA on one side only (816214, 818585, 818586, 820688,
820691; 818585 and 820688 have medNAcc(R) as their second DA site, not used here)):

| mouse | sessions DA L+R + NE | NE L | NE R | NE both | with ME | pair-rule NE side |
|---|---|---|---|---|---|---|
| 800886 | 10 | 10 | 0 | 0 | 9 | L |
| 809487 | 13 | 13 | 1 | 1 | 12 | L |
| 809491 | 3 | 3 | 0 | 0 | 2 | L |
| 815334 | 7 | 6 | 6 | 5 | 5 | L (tie 6:6 → L) |
| 816212 | 18 | 18 | 0 | 0 | 11 | L |

Full table: `inventory_per_mouse.csv`. The ME screen refused 12 of the 51 sessions.

**Primary comparison**: the NE fiber on the pair rule's side (`shared.pairs.pair_filter`, the
NE that M-4 uses): 50 sessions, 5 mice, 38 sessions with ME. "Same" = latNAcc on that side,
"opposite" = the other latNAcc. **That side is L in all 5 mice**, so same vs opposite is
identical to DA_L vs DA_R here. The other 7 units (NE R: 809487 × 1, 815334 × 6) are the only
place where the hemisphere is swapped against a fixed pair of DA fibers (section 3).

## 2. Same vs opposite DA (M-4 measures, mean of mouse means, n = 5 mice)

M-4's `pair_measures` unchanged: z-scored dF/F on the stored grid, 20 Hz; ±3 s cross-correlation;
coherence 0.02–2 Hz; 200 circular shifts ≥ 60 s per session and pair.

| measure | same | opposite | same − opp | mice same > opp | Wilcoxon p | sessions same > opp |
|---|---|---|---|---|---|---|
| DA×NE zero-lag r | 0.200 | 0.216 | −0.016 | 1/5 | 0.44 | 11/50 |
| DA×NE \|peak r\| | 0.225 | 0.228 | −0.003 | 2/5 | 0.63 | 16/50 |
| DA×NE peak lag (s, + NE later) | 0.065 | 0.065 | −0.001 | 2/5 | 1.0 | 27/50 |
| DA×NE \|peak r\| − null | 0.203 | 0.205 | −0.002 | 2/5 | 1.0 | 17/50 |
| DA×NE coherence − null | 0.049 | 0.046 | +0.003 | 3/5 | 1.0 | 21/50 |
| DA×NE task-residual r0 | 0.022 | 0.027 | −0.005 | 1/5 | 0.63 | 6/50 |
| DA×ME zero-lag r | 0.307 | 0.311 | −0.004 | 4/5 | 0.63 | 26/38 |
| DA×ME \|peak r\| | 0.322 | 0.317 | +0.005 | 4/5 | 0.63 | 27/38 |
| DA×ME peak lag (s, + DA later) | −0.064 | −0.028 | −0.036 | 1/5 | 0.25 | 5/38 |
| DA×ME coherence − null | 0.125 | 0.104 | +0.022 | 4/5 | 0.19 | 29/38 |
| task R² of DA | 0.448 | 0.433 | +0.015 | 3/5 | 0.81 | 28/50 |

With 5 mice the smallest two-sided Wilcoxon p is 0.0625, so nothing here can reach 0.05; the
per-mouse values (`m17_same_vs_opposite.png`, `per_animal_main.csv`) are the result.

- **DA–NE coupling does not drop with opposite-side DA.** Mean zero-lag r 0.200 (same) vs 0.216
  (opposite); opposite is higher in 4 of 5 mice and 39 of 50 sessions. Every session's DA×NE peak
  is above its own shift null for both DA fibers (50/50 and 50/50). Lag is the same (≈ +0.06 s).
- **The one mouse that differs, 816212, goes the wrong way for a same-side artifact**: its
  same-side DA_L couples less with NE (r 0.03 vs 0.14) *and* with ME (0.12 vs 0.29), and the task
  model explains less of it (R² 0.37 vs 0.50), in every one of its 18 sessions. Its DA_L has an
  extra component not shared with DA_R (DA_L × DA_R r 0.78–0.93). Without 816212, same and
  opposite are within ±0.07 in every mouse.
- **DA–ME coupling is also unchanged** (r 0.307 vs 0.311; all 38 sessions above the null for
  both fibers). Coherence with ME is slightly higher for DA_L in 4/5 mice (+0.022, p 0.19); since
  "same" = L everywhere, this is an L-vs-R fiber difference, not a same-side effect (ME is not
  lateralised).
- **DA_L and DA_R are nearly the same signal**: zero-lag r 0.88–0.94 per mouse (task-residual
  0.84–0.92); coherence − null 0.66–0.89. The peak lag is one sample (+0.05 s, R later) in 800886,
  815334 and 816212 and 0 in 809487.
- **After the task model** (M-6's kernels, no ME), DA–NE r falls to ≈ 0.02–0.03 for both fibers,
  same − opp −0.005 (1/5 mice). 816212 is negative for both (−0.105 vs −0.071).

## 3. Sessions with NE on both sides (the hemisphere swap)

6 sessions (815334 × 5, 809487 × 1), 12 units (`m17_ne_both_sides.png`, `ne_both_sides_units.csv`).
DA_R couples more with NE than DA_L does whichever NE fiber is used: with NE L, DA_R > DA_L in
6/6; with NE R, in 5/6. Averaging same − opp over the two NE fibers in a session (which cancels
the fiber difference) gives −0.010 to +0.002 (815334 mean −0.006): no same-hemisphere advantage.
The pair-rule side and this check both say the difference between DA fibers is a property of the
fiber, not of its side relative to NE.

## Alternative explanations

- DA_L and DA_R correlate at ~0.9, so "opposite" DA is nearly the same trace: the test can only
  detect a same-side artifact that is a small fraction of the DA signal. A shared artifact that is
  bilateral (whole-head motion, a shared hemodynamic or light-path artifact through the same
  patch cord bundle) would not be caught by this control at all; that is M-18 (isosbestic).
- Same side is confounded with fiber identity (all L): a better or worse fiber on one side can
  hide or fake a same-side effect (816212 shows the size of this). Only 815334's 5 sessions swap it.
- 5 mice, 3 of them with ≤ 10 sessions (809491: 3): mouse-level tests have no power; 816212
  (18 sessions) dominates the session counts.

## What the module would contain

`analysis/contralateral_control.py`: inventory (the table above) → units (session × NE fiber,
DA same/opposite) → M-4's measures per pair (`pair_measures`, copied or promoted to `shared/`
since analysis modules do not import each other) plus DA_L × DA_R → mouse means and the paired
table; the NE-both-sides swap as its own panel; optionally M-6's residual r (task, task + ME).
Figure: per-mouse paired dots (zero-lag r and \|peak r\| − null for DA×NE and DA×ME), DA_L × DA_R
per mouse, the swap panel, one example session.

## Choices I made

- **latNAcc only** as DA on both sides (medNAcc(R) left out, as in the pair rule). Alternative:
  medNAcc(R) as the opposite site for 818585 and 820688 (+2 mice, but a different subregion).
  Would add mice; mixes side with subregion.
- **Primary = NE fiber on the pair-rule side** (L in every mouse); NE R units as a separate check.
  Alternative: every NE fiber as a unit, averaged within session (done first: means within
  0.01, except that DA×ME same vs opp cancels in sessions with both NE fibers). Does not matter.
- **No minimum session count** (809491 has 3, 2 with ME). Alternative: the pair rule's ≥ 3 (same
  set) or a higher bar (drops 809491). Small effect on means.
- **ME-refused sessions kept** for the DA–NE measures (50 sessions) and dropped only for DA×ME
  (38). Alternative: one set of 38 for everything. Unlikely to matter.
- **Signal, grid, lags, nulls as M-4** (z-scored dF/F, stored rows, 20 Hz, ±3 s, 200 shifts ≥ 60 s,
  coherence 0.02–2 Hz); per-session seeds `[0, i]` rather than M-4's one serial generator. Null
  draws differ from M-4's; observed values do not.
- **Task residual: M-6's task model without ME** (kernels −1…4 s), zero-lag r only. Alternative:
  task + ME and the residual cross-correlation; not run.
- **Example session**: the ME session whose same-side DA×NE r0 is closest to the median
  (809487_2025-10-15).

## Open questions for Matt

1. Is the 816212 DA_L component worth a look (one fiber with extra non-shared variance in all 18
   sessions; check its isosbestic / fiber QC)? Should it stay in the M-4/M-6 pair selection?
2. Is 5 mice (all with the same NE side) enough for this control, or should medNAcc(R) be added?
3. Build the module as described, or is the raw look enough for a supplement sentence ("DA from
   the opposite NAc: r 0.216 vs 0.200 same side, 5 mice")?
