# Independent check, stage 2 (signal relations)

Checker run 2026-12-11 on `remote/dane-consolidation`. Nothing in the entry points or the results document was changed.
Scratch reruns are in `/root/capsule/scratch/dane/reorg_check/s2/`.

## 1. Rules

- No analysis file imports another analysis file (`signal_relations.py`, `signal_relations_supp.py`; whole `analysis/` folder
  searched, comment lines ignored). Imports are `shared/*` and external libraries only.
- `git diff --stat origin/remote/dane-movement -- code/dane` lists only added files. The six upstream-owned files and every old
  module in `analysis/` and `fig/` are untouched. New shared files: `coupling.py`, `movement_traces.py` (and others for later stages).
- `Settings` (frozen dataclass) and `LEGACY` exist in both files (`signal_relations.py` lines 79 and 134; supp lines 69 and 116).
- `run` returns a dict with `counts` (lines 741 and 810). `main` writes `settings.json` (lines 1074 and 1110). A usage block sits
  above `__main__` in both. `fig/fig_signal_relations.py` is 14 lines (a little over "about 10": it takes an output folder).
- `run(... table_dir=None ...)` keeps the argument the README lists but does not use it; the docstring says so. Fine.
- `settings.json` holds `run_seconds` (builder 970, rerun 1520), so the file is not byte-identical between runs. Minor: a run
  time does not belong in a settings file.

## 2. Reproducibility

- Main (`python -m analysis.signal_relations --out-dir ... --n-jobs 2`, defaults, clean folder; 25 min at 2 workers under load):
  21 CSV/parquet tables compared, all equal, largest difference 0.0. Three PNGs checked byte-identical. `settings.json` equal except `run_seconds`.
- Supporting (`signal_relations_supp.main(n_jobs=2)`, 25 min): 32 tables compared, all equal, largest difference 0.0. Three PNGs byte-identical. `settings.json` equal except `run_seconds` (1333 vs 1508).

## 3. Equivalence claim

Ran `equiv_signal_relations.py compare` on the existing caches. A cold run is about 75 min (builder's own logs: old code 2,200 s,
new code 2,230 s), so not repeated; the old and new caches are the builder's. The compare stage rewrote the CSV byte-identical
to the committed one (`git status` clean).

- 446 rows, 444 pass, 2 fail (M-4 `sessions_da_ne.coh_null` 4.16e-10 and `sessions_pairs.coh_null` 4.18e-10). Matches the document.
- Explanation (float32 null printed as 8-digit text in the old CSV): tested. The new float32 value written as text the same way
  equals the old CSV value exactly (max difference 0.0 over 127 rows); the relative difference without that step is 5e-8, the size of an 8-digit
  float32 print. Holds.
- Count wording: the document says "14 tables, 12 pass". Two of the 14 rows in the CSV are the float32-text re-comparisons and one
  is a sub-count ("numbers (sessions above null)"); M-4 has 12 distinct tables, 10 pass at 1e-10 and the other two pass in the
  re-comparison. The column counts (102, 100 pass) are right.
- Column sums: 102 + 39 + 20 + 184 + 101 = 446. Right.
- Old/new default table: all rows agree with `equiv_signal_relations_defaults.csv`. "No headline moves by more than 0.01":
  largest is DA-ME r0, 0.306 -> 0.297 (0.009). True.

## 4. Numbers in the document

Checked against `corr_summary.csv`, `corr_comparisons.csv`, `effector_summary.csv`, `movement_in_out*.csv`, `side_vs_bottom.csv`,
`peak_vs_r0.csv`, `counts.csv`, `supp/*`. About 120 numbers.

- Section 2 table (six pairs, r, SEM, mice, sessions above null, coherence): all match. The three p statements and the
  three pair differences (0.21, 0.21, -0.02 / p 0.43) match.
- Section 3 table: all match (DA-NE outside 0.03, 7/10, p 0.28; DA-ME outside 0.03, 12/15, p 0.11; NE-ME 0.29 / 0.46; the three
  outside-minus-all differences). 95/127 matches `units_p_lt_05`.
- Section 4: camera pairs (0.93/0.75/0.95, 0.92/0.68/0.94, 0.90/0.57/0.93) match. 3x, 2.30 vs 0.74, SD 0.71 vs 0.81, 78%, 22-28%,
  51-55% match.
- Section 5 and 6: sign flips (6, 44, 38 of 127; 180 and 87 of 392; 75 of 127), side-vs-bottom, M-17 (200 vs 216, 1/5, p 0.44,
  0.049 vs 0.046, 0.307 vs 0.311), M-5 (9.1, 25.7 per min; 0.15 / 0.29; 0.59 / 0.70; 0.46, 0.16; 0.09 s; -0.32, -0.37), go-cue peak 0.125 and 0.136 match.
- n tables: all rows match `counts.csv` and `supp/counts.csv` (296, 134, 127, 258, 40, 36 = 24 + 2 + 10, 446 = 392 + 54, 111,
  231, 224, 31 of 36, 340 / 53 / 77). Steps subtract correctly: 40 - 4 = 36, 36 - 5 = 31. The "latNAcc 21 sites, 340" row is the
  site rule applied to the 224-session set; consistent. Fits for PL in the effector set are 77 over 72 sessions; the document
  gives only the 220-session total. Fine.
- Mismatches (document line, stated, found):
  1. Line 89: "DA-NE is 0.11 and 0.13" (coherence above null, 0.02-0.1 and 0.1-0.5 Hz). Found 0.1125 and 0.1247, i.e. 0.11 and 0.12. 0.13 is the raw coherence 0.1309.
  2. Line 137 and 158: DA latNAcc x side frame, all time, "0.27". Found 0.2646 (0.26). Both places.
  3. Line 127: lick rate x whisker pad inside bouts "0.16". Found 0.1546 (0.15).
  4. Lines 192-193 (go-cue check): "a dip at about +0.15 s and a peak of about 0.10 at +0.6 s". `supp/cue_curves.csv` (latNAcc, bottom):
     dip at +0.25 s (-0.023 outside bouts; -0.053 outside cue periods) and the maximum at +0.65-0.70 s (0.09 and 0.107). Dip off by 0.1 s,
     peak by 0.05-0.1 s. The curve is smoothed and 50 ms sampled, so the statement is finer than it can be anyway.
  5. Line 206: "14 tables (102 columns), 12 of 14 pass" see point 3 (counting only).

## 5. Figures (6 PNGs read)

All six render. Legend n matches panel signal (DA 13 mice, NE 7 mice, effectors; DA-NE 10; opposite-hemisphere 5 mice with a
legend of session counts).
- Colours: in `correlation.png` and `sensitivity.png` the colours stand for pairs (DA-NE pink, DA-ME blue, NE-ME vermillion, DA-lick
  light blue, NE-lick orange-yellow, ME-lick grey). Pink is also whisker pad in `effectors.png`, yellow is side frame there,
  green is lick rate in both. The same colour means different things across figures. In `supp_gocue_check.png` blue / orange / grey
  are the three masks, again the DA / NE colours. The shared style (DA blue, NE vermillion, ME dark grey) is kept in
  `supp_transients.png` and in the strip panels of `effectors.png` for the bottom frame (dark grey) only. Should fix or at least add
  to the captions: the colour of a pair should not borrow the DA or NE colour for another meaning.
- `supp_transients.png` ME panels are labelled "SD above p1"; the other ME axes say "SD above floor". Minor.
- `correlation.png` top: the trace labels (DA, NE, ME) overlap the first seconds of the traces. Minor.
- `effectors.png`: the strip x labels on the top-left panel are long and slanted but readable. Minor.
- `supp_opposite_hemisphere.png`: mouse 816212 stands apart (DA x ME same 0.12 vs opposite 0.29; DA x NE same 0.03 vs opposite 0.14).
  The text reports only the mean difference (see wording).
- `sensitivity.png`: titles say 6/127, 1/392, 0/111 sign flips, all time; the text lists the all-time DA-NE figure and the
  inside/outside DA-ME figures; consistent.

## 6. Wording

- Line 88: "Coherence shows the same order in every band". Not true for two pairs: DA-ME minus NE-lick rate is +0.028 over all time
  but -0.009 (0.02-0.1 Hz) and -0.040 (0.1-0.5 Hz, p 0.008); DA-lick minus ME-lick changes sign across bands (-0.043, +0.020 at 0.1-0.5 Hz, p 0.56).
  Say "the top pairs keep their order".
- Lines 108-109: "the whole-session DA-NE correlation is carried by the 13% of time the mouse licks". Inside r is 0.20, outside 0.03, so r is
  high inside; but "carried by" is a statement about where the covariance sits, and the time shares and variances differ (DA variance
  is higher in bouts). The alternative (variance, not coupling) is given on the next lines. Reword "is found only in".
- Line 186: "NE lags DA by 0.09 s (centre of the excess, 10/10)". Samples are 50 ms apart, both signals are 3 Hz filtered, and dLight and the
  axon GCaMP have different kinetics. The 0.09 s is a mean over 10 mice (SEM 0.011), not a neural delay. The "Else" line should name indicator kinetics.
  Same for NE-ME "peak at +0.10 s".
- Lines 180-182 "The coupling is not a same-hemisphere effect": 5 mice, smallest possible p 0.0625; the document says so, but the
  sentence in bold is a conclusion. Mouse 816212 (figure) shows a large same-opposite difference in the other direction;
  say "no same-hemisphere advantage detected in 5 mice".
- Section 4 "NE goes with face and body movement whichever camera trace is used": n = 7 mice, p 0.016 (the minimum possible);
  stated with n in the table. Fine.
- "DA's relation with ME is about what licking passes on through ME" (line 144): an inference from three correlations (lick x bottom
  0.55, DA x bottom 0.30, DA x lick 0.51), no partial correlation shown. Reword as "consistent with" or point to stage 3.
- Results without an alternative: section 1 (raw example) and the M-5 coupling list have one; the opposite-hemisphere bullet has none
  except the p-value caveat. Add one (e.g. the two NAc DA signals correlate at 0.88-0.94, so same and opposite carry almost
  the same signal, which is why they cannot differ).

## 7. Open points

No inherited open points were listed for stage 2. One check I ran because the plan raised it: the `corr_summary.csv` mice counts equal
the n in the document for every row (10, 15, 9, 13, 7).

## Findings (sorted)

Blocking: none.

Should fix:
1. `docs/dane_results/stage2_signal_relations.md` line 88: "same order in every band" is false for DA-ME vs NE-lick rate and DA-lick vs ME-lick.
2. Same file lines 192-193: go-cue check dip at +0.15 s / peak at +0.6 s; tables give +0.25 s / +0.65-0.70 s (and the claim is finer than
   the data).
3. Same file line 186: lag 0.09 s without the indicator-kinetics alternative, finer than 50 ms sampling allows.
4. Same file lines 180-182: "not a same-hemisphere effect" is stronger than 5 mice allow.
5. Figures: pair colours reuse DA / NE colours for other meanings (`correlation.png`, `effectors.png`, `supp_gocue_check.png`).

Minor:
6. Line 89 (0.13 -> 0.12), lines 137 and 158 (0.27 -> 0.26), line 127 (0.16 -> 0.15).
7. Line 206 table count wording (12 distinct M-4 tables, not 14).
8. `signal_relations.py` `settings.json` carries `run_seconds`.
9. `supp_transients.png` "SD above p1" label; `fig_signal_relations.py` is 14 lines.

## Verdict

Stage 2 passes. Tables reproduce exactly, the equivalence CSV is what the script writes and the 444/446 claim is right (the two
failures are the float32 print, tested), and about 120 numbers match except four rounding or placement errors and the go-cue
dip/peak times. The wording items are about what the curves can resolve, not about the numbers.
