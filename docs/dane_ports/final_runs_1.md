# Final runs 1: M-2, M-4, M-5 on `DANE_bilateral` + `fip_motion_energy_aligned`

_2026-12-05/06, branch `remote/dane-final-runs-1` (off `origin/remote/dane-movement`)._

Input: `DANE_bilateral` (asset 15f8fac5) and the full ME table `fip_motion_energy_aligned` (fa56230e,
300 sessions). Every module ran with its defaults (pair rule, z-score over the stored rows, seed 0). These
are the defaults `fig/fig_*.py` call, apart from the paths. Outputs are in `/root/capsule/scratch/dane/final/`
(14 MB, of which 7.3 MB is M-5's `large_transients.parquet`); logs are in `final/logs/`. Threads were set to 1
per process.

The comparison columns below:
- **3-mouse check**: the port reports' values on `DANE_3channels_curated` (800886, 818585, 818586),
  using the notebook grid.
- **Notebook**: the saved 9-mouse values (3ch + the 4ch rebuild `ddcccb0f`, which is not attached).

So the final run differs from both in its animals and in curation. It is not a reproduction of either.

## 1. M-4 parallelisation

**Change** (`code/dane/analysis/signal_correlation.py`; only the per-session loop and `main`/argparse
were edited):
- `compute_da_ne` and `compute_pairs` first draw every shift from the one generator, in the serial order:
  - per session, the cross-correlation shifts, then the coherence shifts;
  - section 1 for all sessions before section 2.
  The draws go through the module's `_shifts`, so the integer calls are exactly those a serial run makes.
- Each session's fits then run in a joblib worker. A small `_Replay` object stands in for the generator
  and hands the existing `xcorr_shift_null` / `coherence_shift_null` their pre-drawn arrays in order. It
  checks size and bounds.
- `n_jobs` was added to `compute_da_ne`, `compute_pairs`, `run` and `main`, and `--n-jobs` to the command
  line. The default is 1.
- Helper definitions and imports are untouched. The S-9 helper move keeps `_shifts` importable here as an
  alias, so the change needs no edit after that merge.

**Identity check.** Input: the 3ch check from the M-4 port report (`DANE_3channels_curated`,
`--notebook-window`, `fip_motion_energy_aligned`). Both runs are listed below. The tables were compared with
`docs/dane_ports/final_runs_1_m4_identity.py`.

| run | code | n_jobs | wall time |
|---|---|---|---|
| before | before the change | 1 | 1086 s (shared machine; the port report had 997 s) |
| after | after the change | 6 | 289 s |

| table | shape | max \|diff\| | NaN pattern same | text same |
|---|---|---|---|---|
| animals_bands.csv | 3×10 | 0 | yes | yes |
| animals_da_ne.csv | 3×8 | 0 | yes | yes |
| animals_pairs.csv | 3×19 | 0 | yes | yes |
| band_comparisons.csv | 9×5 | 0 | yes | yes |
| coherence_curves.csv | 7695×6 | 0 | yes | yes |
| counts.csv | 8×3 | 0 | yes | yes |
| numbers.csv | 33×9 | 0 | yes | yes |
| pair_comparisons.csv | 6×5 | 0 | yes | yes |
| pair_rule.csv | 5×6 | 0 | yes | yes |
| sessions_da_ne.csv | 36×24 | 0 | yes | yes |
| sessions_pairs.csv | 99×25 | 0 | yes | yes |
| xcorr_curves.csv | 2178×6 | 0 | yes | yes |

**Verdict: identical** (max |diff| 0 in all 12 tables). Speed-up with 6 workers: 3.8×. Loading, which
is serial, and the uneven session lengths keep it under 6×.

## 2. n at every filter (the same for M-2, M-4 and M-5)

| step | sessions | animals |
|---|---|---|
| session table (`DANE_bilateral`) | 296 | 15 |
| same-side DA+NE pairs (session × side) | 134 | 10 |
| one side per animal, ≥ 3 sessions (pair rule) | 127 | 10 |
| dropped from the ME sections: refused by the video screen | 20 | |
| dropped from the ME sections: no row in the ME table | 1 | |
| usable bottom-camera ME | 106 | 10 |

Per animal, sessions (with ME): 800886 10 (9), 809487 13 (12), 809491 3 (2), 815334 6 (4), 816212 18 (11),
816214 5 (5, the only right-side animal), 818585 18 (17), 818586 22 (21), 820688 19 (14), 820691 13 (11).
- No animal was dropped by the ≥ 3-session rule.
- 809487 has 1 session on the right side and 815334 has 6; both used the left side.
- Compared with the notebook, 808054 is absent and 809491 drops from 20 sessions to 3 (curation; see the
  M-2 port report). 820688 and 820691 are new.

**Sessions of the 3ch mice: `DANE_bilateral` vs the 3ch asset.** Both assets hold the same sessions
(800886: 15 / 15; 818585: 32 / 31; 818586: 23 / 22). The difference is which fibers survive curation:
- In 800886's 5 extra sessions (2025-08-22, -25, -27, -29, 09-09), the 3ch asset keeps only `latNAcc(L/R)-DA`.
  `DANE_bilateral` also keeps `PL(L)-LCAxonCa`, so the session becomes a pair.
- 818585 is the same story: 16 sessions gain `PL(L)`. 6 of the 3ch asset's 8 pair sessions are not pairs in
  `DANE_bilateral`, giving 18 in total.
- 818586 loses 2026-01-30, which is not in `DANE_bilateral`.
- On a session both assets hold (800886_2025-09-03), the traces agree at r = 0.999–0.9999 on the same grid.

So the 3ch mice's per-mouse values move here mainly through which sessions they contribute.

## 3. M-2 `movement_responses`

**Command** (from `code/dane/`; 65 s):
`python -m analysis.movement_responses --data-dir /root/capsule/data/DANE_bilateral/ --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane/final`
Outputs: `final/movement_responses_pairs/`.

**Headline numbers.** Each cell is mean / Wilcoxon p / animals positive. A response is the mean over
0–1 s minus the mean over −1 to −0.2 s.

| measure | final (10) | 3-mouse check (3) | notebook (9) |
|---|---|---|---|
| ME onsets per minute | 4.574 / 0.0020 / 10/10 | 3.781 / 0.25 / 3/3 | 5.091 / 0.0039 / 9/9 |
| DA instructed, rewarded | 2.009 / 0.0020 / 10/10 | 2.172 / 0.25 / 3/3 | 1.996 / 0.0039 / 9/9 |
| DA instructed, unrewarded | 0.321 / 0.0195 / 8/10 | 0.254 / 0.25 / 3/3 | 0.315 / 0.0117 / 8/9 |
| DA uninstructed lick bout | −0.049 / 0.275 / 3/10 | −0.158 / 0.50 / 1/3 | −0.047 / 0.570 / 3/9 |
| DA movement, no lick | 0.069 / 0.037 / 9/10 | 0.075 / 0.25 / 3/3 | 0.082 / 0.039 / 8/9 |
| NE instructed, rewarded | 1.120 / 0.0020 / 10/10 | 1.455 / 0.25 / 3/3 | 1.272 / 0.0039 / 9/9 |
| NE instructed, unrewarded | 0.787 / 0.0020 / 10/10 | 1.095 / 0.25 / 3/3 | 0.911 / 0.0039 / 9/9 |
| NE uninstructed lick bout | 0.477 / 0.0020 / 10/10 | 0.546 / 0.25 / 3/3 | 0.563 / 0.0039 / 9/9 |
| NE movement, no lick | 0.373 / 0.0039 / 9/10 | 0.200 / 0.50 / 2/3 | 0.525 / 0.0078 / 8/9 |
| ME instructed, rewarded | 1.600 / 0.0020 / 10/10 | 1.668 / 0.25 / 3/3 | 1.627 / 0.0039 / 9/9 |
| ME instructed, unrewarded | 0.969 / 0.0020 / 10/10 | 1.141 / 0.25 / 3/3 | 1.013 / 0.0039 / 9/9 |
| ME uninstructed lick bout | 0.541 / 0.0020 / 10/10 | 0.545 / 0.25 / 3/3 | 0.562 / 0.0039 / 9/9 |
| ME movement, no lick | 0.425 / 0.0020 / 10/10 | 0.143 / 0.25 / 3/3 | 0.469 / 0.0039 / 9/9 |
| DA uninstructed − instructed unrewarded | −0.370 / 0.0020 / 0/10 | −0.412 / 0.25 / 0/3 | −0.361 / 0.0039 / 0/9 |
| DA no-lick movement − uninstructed bout | 0.118 / 0.0137 / 8/10 | 0.232 / 0.25 / 3/3 | 0.129 / 0.074 / 7/9 |
| NE uninstructed − instructed unrewarded | −0.310 / 0.0137 / 2/10 | −0.549 / 0.25 / 0/3 | −0.348 / 0.0117 / 1/9 |
| NE no-lick movement − uninstructed bout | −0.104 / 0.375 / 4/10 | −0.347 / 0.25 / 0/3 | −0.038 / 0.734 / 4/9 |

Events per session, mean over animals:

| type | final | notebook |
|---|---|---|
| instructed rewarded | 221 | 223 |
| instructed unrewarded | 254 | 255 |
| uninstructed lick bouts | 390 | 212 |
| movement without licking | 74 | 103 |

Against the notebook, 16 of the 17 rows keep both sign and significance at p < 0.05. The change:
- DA no-lick movement − uninstructed bout is now p = 0.014 (8/10); it was 0.074.
- DA movement without licking is significant again (p = 0.037, 9/10). In the M-2 port's 8-animal hybrid run
  it was not.

**What else could explain each result:**
- *ME onsets per minute (4.6, below the notebook's 5.1):* a different animal set (808054 and most of 809491
  out, 820688 and 820691 in). Not a change in behaviour.
- *DA large only for rewarded instructed licking:* it is a reward/RPE response that coincides with the lick
  bout, not a movement response. The 0–1 s window holds the reward, and the trace peaks at about +0.35 s.
- *DA small but positive for movement without licking (0.07, 9/10):*
  - the onset-locked ME spike (3.6 SD) could leak into the DA channel as motion artefact;
  - 5.8 % of these events have a go cue within ±1 s (exposure table in the M-2 port report).
- *DA uninstructed lick bout ≈ 0 against instructed unrewarded 0.32:* the instructed response includes the
  go-cue response, since a bout starts ≤ 2 s after the cue.
- *NE positive for all four types:* NE tracks movement (ME) generally. It could equally be arousal that
  comes with any movement, or motion artefact in the PL fiber.
- *NE movement without licking (0.37, against the notebook's 0.53):* these events start from a raised NE
  and ME baseline (next paragraph), so the baseline subtraction removes part of the response. The size
  depends on how often onsets fall inside ongoing movement, which differs by animal (809491 −0.02, 816212 0.09).

**Figures:**
- `final/movement_responses_pairs/me_onsets.png`: at ME onsets, ME peaks at 0 (3.6 SD above the floor). DA
  rises to about 0.5 z at 0 s; NE rises from about −0.5 s and peaks at about 1.25 z at +0.15 s. Both start
  rising before the onset, because ME has already been rising for about 1 s.
- `final/movement_responses_pairs/movement_types.png`: traces and per-animal responses for the four types.
  - DA (a): a large peak only for rewarded licking, a sharp short peak then a dip for unrewarded, and almost
    nothing for the other two.
  - NE (b): peaks for all four types.
  - ME (c): the rewarded trace stays high for 3 s (consummatory licking).

**The raised baseline before movement without licking.** In the traces, ME before these onsets sits at
about 1.4 SD above the floor (instructed types about 0.75; uninstructed bouts about 1.1), and NE sits at
+0.35 to +0.5 z from −2 s on. These onsets are ME threshold crossings with no lick in −0.5…+1 s, so many fall
inside ongoing movement. The M-2 port's exposure table on the hybrid input shows this:
- 10.6 % of these events have another event of the same type within ±1 s;
- 22.8 % within −2…+3 s;
- 56 % have an event of any type within −2…+3 s.

The response measure (0–1 s minus −1…−0.2 s) is therefore relative to an already raised level. This is an
analysis choice of M-2 (no censoring, Matt 2026-12-05) and I left it as is.

**Surprises:** uninstructed lick bouts per session went from 212 to 390, driven by 809491 (980 per session,
2 ME sessions) and 815334 (705). This was already seen in the port (313 on the hybrid input). No sessions
were refused beyond the 21 above, and there were no warnings.

## 4. M-4 `signal_correlation`

**Command** (from `code/dane/`; 805 s with 5 workers):
`python -m analysis.signal_correlation --data-dir /root/capsule/data/DANE_bilateral/ --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane/final --n-jobs 5`
- It ran with 5 workers because the 1-worker baseline of the identity check was running beside it (6 in
  total).
- It used the same code as the "after" run. That run's identity check passed, so these numbers equal an
  `n_jobs=1` run.

Outputs: `final/signal_correlation/`. Section 1 has 127 sessions / 10 animals; section 2 has 106 / 10.

**Headline numbers** (mean over animals; p = Wilcoxon; the last column is sessions above their own shift
null at p < 0.05):

| § | measure | final (10) | 3-mouse check (3) | notebook (9) | sessions p<.05, final |
|---|---|---|---|---|---|
| 1 | DA–NE peak r | 0.217 (p 0.002, 10/10) | 0.281 | 0.272 (0.0039, 9/9) | 127/127 |
| 1 | DA–NE peak \|r\| − null | 0.205 | 0.258 | 0.255 | 127/127 |
| 1 | DA–NE peak lag (s, + = NE later) | 0.125 (p 0.010, 8/10) | 0.151 | 0.023 (0.33, 6/9) | |
| 1 | DA–NE zero-lag r | 0.209 | 0.260 | 0.260 | |
| 1 | DA–NE coherence 0.02–2 Hz − null | 0.048 | 0.062 | 0.064 | 127/127 |
| 2 | DA–NE peak r / lag / coh − null | 0.215 / 0.136 / 0.048 | 0.277 / 0.160 / 0.060 | 0.265 / 0.027 / 0.063 | 106, 105/106 |
| 2 | DA–NE coh − null by band (0.02–0.1, 0.1–0.5, 0.5–2 Hz) | 0.115, 0.122, 0.025 | 0.143, 0.170, 0.028 | 0.127, 0.161, 0.035 | 105, 104, 103 /106 |
| 2 | DA–ME peak r / lag / coh − null | 0.317 / −0.143 (p 0.078) / 0.113 | 0.324 / −0.236 / 0.127 | 0.326 / −0.059 / 0.115 | 106/106 |
| 2 | DA–ME by band | 0.209, 0.160, 0.097 | 0.195, 0.182, 0.109 | 0.197, 0.177, 0.096 | |
| 2 | NE–ME peak r / lag / coh − null | 0.575 / 0.105 (p 0.002, 10/10) / 0.276 | 0.625 / 0.106 / 0.275 | 0.627 / 0.171 / 0.329 | 106/106 |
| 2 | NE–ME by band | 0.627, 0.563, 0.184 | 0.705, 0.598, 0.169 | 0.684, 0.639, 0.230 | |
| 2 | zero-lag r DA–NE / DA–ME / NE–ME | 0.207 / 0.306 / 0.528 | 0.258 / 0.302 / 0.588 | 0.255 / 0.308 / 0.581 | |
| 2 | pair comparisons, peak r: DA–NE − NE–ME / DA–NE − DA–ME / DA–ME − NE–ME | −0.360 / −0.102 / −0.258 (all p 0.002, 0/10) | n = 3 | −0.362 (0/9) / n.p. | |

Band comparisons: NE–ME > DA–ME > DA–NE in every band (p ≤ 0.014), except DA–ME vs NE–ME at 0.5–2 Hz
(p 0.064, 2/10).

**What else could explain each result:**
- *DA–NE peak r lower than the notebook's (0.22 vs 0.27):* the animal set and curation, not the code.
  - 816212 (mean 0.04, 5 of 18 sessions negative) and 820688 (0.09, 4 of 19 negative) are new or have many
    more sessions here.
  - In those sessions the largest |r| within ±3 s is a negative lobe (820688: at +1.2 to +2.4 s; 816212: at
    −0.3 s), while r at 0 stays small and positive.
  - "Peak r" therefore flips sign between sessions when the zero-lag coupling is weak. Zero-lag r (0.209) is
    the steadier summary.
- *DA–NE lag +0.125 s, now significant (notebook 0.023, n.s.):*
  - It is carried by 820688 (+0.45), 815334 (+0.24) and 818585 (+0.23). The first and last are sign-flipped
    or long-lag sessions.
  - Six animals sit at 0–0.12 s.
  - Alternatives: different indicator kinetics (GCaMP in LC axons against dLight), or fiber placement. It
    should not be read as NE following DA on its own.
- *Coherence highest at about 0.15 Hz for every pair:* the trial rhythm. The task structure (cue, licking,
  reward every few seconds) drives all three signals, so shared task timing, not a direct DA–NE link, could
  produce it.
- *NE–ME ≫ DA–ME > DA–NE:* NE follows movement closely (peak 0.58 at +0.1 s, NE later). Two alternatives:
  - motion artefact in the PL fiber;
  - arousal shared by both.

  DA–NE coupling could be largely what both share with movement and task (M-6 addresses this).
- *DA–ME lag −0.14 s (DA before ME), not significant:* driven by 818585 (−0.90) and 816212 (−0.31). The
  others sit near 0. The lag of a broad, asymmetric peak is poorly defined.

**Figures:**
- `final/signal_correlation/da_ne.png`: §1.
  - a–c, e: the example session 800886_2025-09-03 (peak r +0.31 at 0 s; coherence p = 0.005; the same as in
    the port).
  - d: animal-mean cross-correlation peaks at about 0.22 just after 0, with a long tail at + lags. One
    animal's curve is broad and peaks late.
  - f: animal-mean coherence peaks at about 0.15 Hz and is far above the shift null.
  - g: peak r per session by animal. The negative sessions of 816212 and 820688 are visible.
  - h: peak lag per session. 820688 has sessions at +1.3 to +2.4 s and 816212 one at −1.65 s.
- `final/signal_correlation/pairs_example.png`: §2 on the same session: DA, NE and ME traces, the three
  cross-correlations (NE–ME 0.57 at +0.15 s) and coherences, and the table. Identical values to the port's.
- `final/signal_correlation/pairs_summary.png`: §2 over animals.
  - Cross-correlation: NE–ME is about 0.57 just after 0, DA–ME about 0.31 at 0 with a long left shoulder
    (ME before DA builds slowly), DA–NE about 0.21.
  - Coherence: NE–ME 0.6–0.7 below 0.2 Hz.
  - Strips: peak r, lag (DA–ME n.s., with the 818585 outlier at −0.9 s) and coherence.
- `final/signal_correlation/signal_me_xcorr.png`: DA × ME and NE × ME per animal. NE × ME is consistent across
  animals. DA × ME varies more in shape, and one animal has a dip after 0.
- `final/signal_correlation/pairs_bands.png`: coherence − null by band. NE–ME is highest everywhere and drops
  at 0.5–2 Hz; DA–NE is about 0.12 in the two slow bands and about 0.025 at 0.5–2 Hz.

**Surprises:**
- The sign flips of DA–NE peak r in 816212 and 820688 (above).
- 816214 (right side) has the highest DA–NE and NE–ME correlations (0.36, 0.79). This fits its slow NE
  signal (§5, surprises).
- No session failed, and none needed a warning beyond the filtered "Mean of empty slice".

## 5. M-5 `transients`

**Command** (from `code/dane/`; 96 s):
`python -m analysis.transients --data-dir /root/capsule/data/DANE_bilateral/ --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane/final`
Outputs: `final/transients/`.

n beyond §2:

| | ≥ 1 z peaks | large ≥ 2 z | with a partner | solo |
|---|---|---|---|---|
| DA | 169,760 | 85,814 | 74,452 | 11,362 |
| NE | 466,708 | 245,294 | 98,325 | 146,969 |

- Section 4: all 106 sessions have ≥ 3 events in each of the four groups.
- Size ρ: all 10 animals have ≥ 20 matched pairs in every context.

**Headline numbers:**

| measure | final (10) | 3-mouse check (3) | notebook (9) |
|---|---|---|---|
| large DA / NE per min | 9.13 / 25.72 | 9.51 / 20.95 | 8.72 / 20.32 |
| DA / NE solo fraction (chance) | 0.147 (0.288) / 0.588 (0.704) | 0.138 / 0.533 | 0.174 / 0.551 |
| DA → NE / NE → DA coupling | 0.463 / 0.159 (both 10/10, p 0.002) | 0.548 / 0.237 | 0.520 / 0.227 |
| lag centre (s, + = NE later) | +0.096 (10/10) | +0.110 | +0.088 |
| size ρ rewarded / unrewarded / cue-no-resp / licking / quiet | 0.067** / 0.064* / 0.020 / 0.049 / 0.084* | 0.097 / −0.021 / 0.033 / 0.090 / 0.102 | 0.106 / 0.058 / −0.003 / 0.065 / 0.130 |
| ME −0.5…0.5 s: DA with NE / DA solo / NE with DA / NE solo | 1.633 / 1.315 / 1.550 / 1.175 | 1.683 / 1.343 / 1.665 / 1.171 | 1.676 / 1.255 / 1.650 / 1.263 |
| ME solo − with: DA / NE | −0.318 / −0.374 (both 0/10) | −0.340 / −0.494 | −0.422 / −0.387 |
| peak ME (same order) | 2.113 / 1.590 / 1.961 / 1.582 | 2.150 / 1.566 / 2.059 / 1.542 | 2.132 / 1.472 / 2.141 / 1.764 |
| time of peak ME (same order, s) | −0.030 / +0.045 / −0.110** / −0.135** | −0.017 / +0.117 / −0.083 / −0.133 | −0.022 / −0.044 / −0.100 / −0.122 |

(* p < 0.05, ** p < 0.01, Wilcoxon over 10 animals.)

**What else could explain each result:**
- *NE has 2.8× more large transients than DA, and 59 % of them are solo:*
  - NE z-scores carry much more fast power: in most animals 8–17 % of the power is above 2 Hz, against
    0.6–2.6 % for DA.
  - Some "large" NE peaks may therefore be noise or fast fluctuation that a 2 z prominence threshold admits,
    and those would be solo by chance.
  - The solo fraction is below chance (0.70) in every animal, so there is real coupling on top.
- *DA→NE coupling (0.46) > NE→DA (0.16):* asymmetric rates. With NE peaks 2.8× more common, a DA peak finds
  an NE partner easily, and most NE peaks cannot have a DA partner. Chance correction removes the rate effect
  only to first order.
- *Lag centre +0.1 s (NE later):* indicator kinetics (dLight is fast, GCaMP in axons slower), or the
  detection smoothing. Not necessarily a later NE release.
- *Partnered transients carry more ME than solo ones:* shared transients happen at task events with
  movement (licking, reward), so movement and task context are confounded.
  - Solo NE is most common in "quiet" (panel f, 0.77), and the context mix differs between groups.
  - The plan's open item ("solo vs partnered ME within task context") is the test.
- *Size ρ positive only for rewarded / unrewarded / quiet:* the reward-locked DA and NE responses co-vary in
  size because both scale with something trial-wise (RPE, arousal), not through a DA–NE link.
- *ME peaks about 0.1 s before NE peaks:* movement could drive the NE signal (or its artefact), or the slower
  NE indicator could delay the NE peak.

**Figures:**
- `final/transients/transients_solo.png`: §1 in the solo view.
  - a: the schematic (800886_2025-09-03, 2256–2276 s), with one solo DA and two solo NE peaks.
  - b: rates (NE about 26 per min, one low animal).
  - c: solo against chance.
  - d: coupling (DA→NE above NE→DA in every animal).
  - e: the solo fraction falls with size.
  - f: solo fraction by context, highest for NE in "quiet".
  - g–h: traces around peaks. The NE trace around solo DA peaks dips at 0 by construction: solo means no NE
    peak ≥ 1 z within ±0.5 s.
- `final/transients/transients_shared.png`: the same as shared fractions.
- `final/transients/matched_pairs.png`: (a) the nearest-NE lag histogram has an excess over the shifted NE
  train within ±0.3 s, peaking at +0.2 s; (b) size ρ by context.
- `final/transients/me_at_transients.png`: ME around partnered and solo transients.
  - Partnered transients peak higher (DA 2.07, NE 1.95).
  - Solo DA has a pre-peak ME bump at about −0.8 s and a dip just before 0. This fits solo DA peaks that
    follow a movement by about 1 s, or a DA rise during a pause.
  - Solo NE's ME is brief and falls back below baseline by +0.5 s.
- `final/transients/me_at_transients_peak.png`: peak ME and its time. ME peaks before NE peaks in every
  animal; for DA the timing is not consistent (solo DA: one animal at +0.45 s).

**Surprises:**
- **816214's NE rate is 9.4 per minute** (others 16.8–32.7), with DA chance-solo 0.71.
  - It is the only animal recorded on the right side (`PL(R)-LCAxonCa`).
  - Its NE z-trace is far smoother than the others': autocorrelation at 0.25 s 0.875 (others 0.23–0.62);
    power above 2 Hz 1.1 % (others 6–17 %).
  - A smooth trace has fewer local maxima with 2 z prominence, so fewer large transients. The next-lowest NE
    rate, 818586 (16.8), is also the next-smoothest (0.615).
  - So the NE rate tracks the NE trace's high-frequency content: the fiber or its noise level, not
    necessarily LC activity.
  - 816214 also has the highest DA–NE and NE–ME r in M-4.
- 816212 has 2 of 18 sessions (and 818585 has 1 of 18) where DA→NE coupling is not above its shift null.
  - The two 816212 sessions also fail for NE→DA.
  - These 3 sessions are those with zero or negative zero-lag DA–NE r in M-4: 816212_2025-11-13 r0 0.005,
    816212_2025-12-24 r0 −0.19 (coupling −0.09), 818585_2026-01-20 r0 0.03.
- **The M-5 example window is 2256–2276 s here; the 3-mouse check had 2272–2292 s.**
  - It is the asset, not the grid. I ran 800886 alone in three settings:

    | asset | grid | window (s) |
    |---|---|---|
    | `DANE_bilateral` | notebook | 2256–2276 |
    | `DANE_bilateral` | stored | 2256–2276 |
    | 3ch | stored | 2272–2292 |

  - Both assets give the same grid for this session (t0 −0.95 s, 89,857 samples), and the traces agree at
    r = 0.999–0.9999.
  - The window is the one nearest the session middle that holds a shared DA, a solo DA and a solo NE peak.
    In 2258–2274 s the only candidate solo DA peak is at 2272.05 s.
  - In the 3ch asset that peak has an NE partner of prominence 1.029 z at lag 0, just above the 1 z partner
    level, so it is "shared". In `DANE_bilateral` that NE bump falls below 1 z, so the peak is solo (the
    nearest NE peak is at −0.85 s) and the earlier window qualifies.
  - This is a threshold edge case from the re-processing, not a code difference.

## 6. Choices I made

| choice | main alternative | likely matters? |
|---|---|---|
| M-4: pre-drawn shifts handed to the unchanged helpers through a stand-in generator (`_Replay`), because the helper signatures were off limits | add a `shifts=` argument to the helpers, as M-6's `band_corr_with_null` has | No for results (identical tables); it does tie the code to `_shifts`, which S-9 keeps as an alias |
| M-4: joblib (loky processes), signals only sent to workers | threads, or multiprocessing over whole records | No |
| Final M-4 with 5 workers (the baseline was running beside it), threads = 1 per process | 6 workers after the baseline | No; timing only |
| Module defaults for all three (pair rule, stored-row window, seed 0), as `fig/fig_*.py` | notebook window / site rule | Window: ≤ 0.0023 on M-4 means (port report). Site rule: Matt's decision, not run |
| Identity check on the 3ch input with `--notebook-window` (the port's check) | check on `DANE_bilateral` | No; the code path is the same |
| Investigated 816214 with lag autocorrelation and Welch power fractions of the z-traces (diagnostic only, not saved as a module output) | look at raw traces or the fiber QC | No for the results; it is an explanation, not a filter |
| Left M-2's raised baseline and M-5's partner threshold untouched (reported only) | censor overlapping events, or re-baseline | Possibly, for the size of the no-lick NE response; Matt's call |
| Deleted the identity-check folder (`/root/capsule/scratch/dane/final_runs_1_m4check/`) after recording the table here; kept `final/` (14 MB) | keep both | No |
