# Branch ledger and scratch manifest, 2026-12-17

Recorded before the cleanup of merged work branches (plan item I-8). Every branch below had zero commits outside
`remote/dane-movement` when recorded; its commits stay reachable from that branch through the `--no-ff` merge named
here. To recreate a branch name: `git branch <name> <tip>`.

## Branches deleted (local and on GitHub)

| branch | tip | date | merged by | last commit |
|---|---|---|---|---|
| `remote/dane-c-check-12` | `501a877` | 2026-12-11 | `e90046f` | Independent check of stages 1 and 2 (signals overview, signal relations) |
| `remote/dane-c-check-36` | `e2614d8` | 2026-12-12 | `4186c57` | Check of stage 3 (encoding_model) and stage 6 (precue_state): reports and check scripts |
| `remote/dane-c-check-45` | `93831f7` | 2026-12-12 | `3c15926` | Independent checks of stage 4 (outcome coding) and stage 5 (trial coupling) with check scr |
| `remote/dane-c-check-xstage` | `c2fd630` | 2026-12-12 | `cdfd17d` | Add cross-stage consistency check of the six DA/NE results documents |
| `remote/dane-c-encoding-model` | `968d72b` | 2026-12-12 | `e1ec0e0` | Merge origin/remote/dane-consolidation (stage 4 and 5 checks, stage 5 wording) into remote |
| `remote/dane-c-final-docs` | `dd2238a` | 2026-12-12 | `27768f8` | code/dane README: ME onset rule, stage 2 lick note, colour convention |
| `remote/dane-c-fix-12` | `61dbbf4` | 2026-12-12 | `b0acbfa` | Stage 2 results: colour mapping and run_info.json noted; regenerated figures (tables uncha |
| `remote/dane-c-fix-36` | `3455b5f` | 2026-12-12 | `bba6939` | Stage 6 results: seconds vs trials both comparisons, DA-RT relation two thirds with the ta |
| `remote/dane-c-fix-45` | `c4620ef` | 2026-12-12 | `a755dc6` | Stage 4 equivalence: --live reruns c1, M-7, M-8, M-9 (step 3 + step 2 kernels) and M-10 (d |
| `remote/dane-c-outcome-coding` | `7d9b8a0` | 2026-12-11 | `b152719` | R-4: equivalence tables (28/30 pass at 1e-10; 2 stale-reference rows explained) and old vs |
| `remote/dane-c-outcome-supp` | `ad2a96a` | 2026-12-12 | `be5887e` | Stage 4 results: supporting section on RPE decoding (M-11) with n, raw look, decoders, ME  |
| `remote/dane-c-precue-state` | `6f9e993` | 2026-12-11 | `6e71692` | R-6: stage 6 results document and figures (run time 760 s + 61 s supp) |
| `remote/dane-c-shared` | `2f7105e` | 2026-12-10 | `a63d720` | R-0 equivalence: docs/dane_reorg/equiv_shared.py and its table (71/71 comparisons within 1 |
| `remote/dane-c-signal-relations` | `a572206` | 2026-12-11 | `660f5e2` | Stage 2 results doc and figures; old-vs-new default headline table; effector figure shows  |
| `remote/dane-c-signals-overview` | `f80b880` | 2026-12-11 | `19d2a29` | R-1 stage 1 entry point signals_overview (+ _supp): DA, NE and ME by outcome, four movemen |
| `remote/dane-c-trial-coupling` | `01a3d9a` | 2026-12-11 | `0b8f616` | R-5 stage 5 trial_coupling: 0.33-1 s removal figure, integer quintile ticks; equivalence 2 |
| `remote/dane-r-check-iso` | `9f37942` | 2026-12-16 | `6b6d0d0` | Check of A-1 isosbestic control: cache, beta/r, events, power and injection, scaling, doc  |
| `remote/dane-r-check-no-movement` | `ca5b46f` | 2026-12-16 | `4b5df5f` | Check of A-2 no-movement controls (stage 1): definition, match quality, recomputation, win |
| `remote/dane-r-check-reverse` | `575a34e` | 2026-12-16 | `14c5201` | Check of stage 3 A-4 (opposite fit window) and A-3 (reverse model): independent refit, lag |
| `remote/dane-r-check-stage4-supp` | `ec5f6fb` | 2026-12-16 | `cb95786` | Independent check of stage 4 supporting sections I-3, I-4: F1-F4 reproduced, minimum stati |
| `remote/dane-r-check-stage6-supp` | `1618153` | 2026-12-16 | `105eddf` | Check of I-2 (stage 6 tail sections): rebuilt tails and slopes, leak and guard tests, move |
| `remote/dane-r-iso-control` | `1fe0873` | 2026-12-16 | `7bd1046` | A-1 fix round: results document rewritten (NE bounds, DA not a clean control: sign test, t |
| `remote/dane-r-iti-reel` | `c1099a6` | 2026-12-14 | `eef4f11` | ITI transient reel: 3 z events, 2 per mouse per category (clips.csv, clip traces, triggere |
| `remote/dane-r-no-movement` | `a920a5a` | 2026-12-16 | `bc5fc36` | Stage 1 A-2 fix round after the independent check: both exclusion windows stored, balance, |
| `remote/dane-r-rerun` | `27d7e48` | 2026-12-16 | `6cf7947` | I-5 ledger: A-1..A-4 and I-2..I-5 done with their merge commits; open notes after the reru |
| `remote/dane-r-reverse-model` | `0f43af6` | 2026-12-16 | `a463679` | Stage 3 A-3: one-off rigorous null (50 shifts, on request) for the four main added-last ro |
| `remote/dane-r-reward-time` | `ba385a5` | 2026-12-15 | `94b3b2e` | M-12 leftovers 3: outcome-aligned DA and NE traces by time since the last earned reward (r |
| `remote/dane-r-stage4-supp` | `f58c0e4` | 2026-12-16 | `2c1ec72` | Stage 4 wording after the check: omission floor as a graded, sub-additive floor-like resul |
| `remote/dane-r-stage6-supp` | `661952a` | 2026-12-16 | `9b81dcf` | Stage 6 results section 8 fix round: T1 variants table and rewritten answer, NE wording, T |
| `remote/dane-r-stage6-wording` | `57755d5` | 2026-12-16 | `215222d` | Stage 6 answer 3: ME's slope is +0.001 at gain 0, so 'positive at every gain' holds above  |

## Branches kept

- `remote/dane-movement`: the base for all DA/NE work.
- `remote/dane-figure-plan` (merged 2026-12-17, `6cf5a8a`), `remote/dane-consolidation`, `remote/dane-deck-figures`,
  `remote/dane-wip-tail-rpe-figs`: merged; kept until figures and decks are settled.
- `main`, `wild`, tags and older local-only branches: not part of this cleanup.

## Worktrees removed

21 of the 27 agent worktrees under `.claude/worktrees/` (one per builder or checker), each clean when removed (no
modified, untracked or ignored files beyond bytecode), and all 27 local `worktree-agent-*` branches (all at the commit
of `main` they were created from). Six worktrees were locked by the session that created them and stay until it ends:
`remote/dane-r-check-reverse`, `-check-stage6-supp`, `-iso-control`, `-no-movement`, `-reverse-model`, `-stage4-supp`
(local branch names only; their GitHub branches are deleted and their commits are in `remote/dane-movement`).

## Scratch manifest (`/root/capsule/scratch/dane/`, not in git; nothing deleted)

Outputs are regenerated by the code in this repository; sizes at the time of recording.

| folder | size | what |
|---|---|---|
| `cache` | 527M | shared record caches |
| `consolidation` | 24M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `deck` | 2.8M | slide deck sources |
| `final` | 14M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `iso_cache` | 2.2G | processed-NWB Iso and sensor traces fetched from S3 (A-1) |
| `iti_reel` | 515M | ITI movement reel (I-7) |
| `m10` | 350M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m11` | 1.9M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m12` | 1.9G | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m14` | 656M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m16` | 695M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m16_before_interp_fix` | 2.5M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m16_fix` | 116K | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m17` | 1.3M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m7` | 386M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m8` | 33M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `m9` | 711M | M-9 record cache |
| `me_task` | 5.9M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `movement_responses` | 1.1G | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `paper_panels` | 2.5M | paper panel tables (fig/paper_2026_12) |
| `r_check_iso` | 468K | A-1 checker working files |
| `r_check_no_movement` | 581M | A-2 checker working files |
| `r_check_reverse` | 184K | A-3/A-4 checker working files |
| `r_check_stage4_supp` | 452M | I-3/I-4 checker working files |
| `r_check_stage6_supp` | 586M | I-2 checker working files |
| `r_iso_control` | 20M | A-1 builder outputs; identical to reorg/iso_control |
| `r_no_movement` | 42M | A-2 builder outputs; identical tables in reorg/signals_overview |
| `r_rerun` | 1.1M | paper panels regenerated against the rerun |
| `r_reverse_model` | 2.2G | A-3/A-4 builder outputs and the one-off rigorous null; standard tables identical to reorg/encoding_model |
| `r_stage4_supp` | 272M | I-3/I-4 builder outputs; identical tables in reorg/outcome_coding/supp |
| `r_stage6_supp` | 275M | I-2 builder outputs; identical tables in reorg/precue_state/supp_tail |
| `r_stage6_wording` | 160M | T7 gain tables; identical in reorg |
| `reorg` | 7.3G | stored outputs of the six stages + iso control (rerun 2026-12-17); read by panels and documents |
| `reorg_check` | 1.6G | consolidation checkers (2026-12-12) |
| `reorg_prev_fix12` | 1.2G | stage 1-2 outputs before fix round 12 |
| `reorg_snapshot_2026-12-13` | 7.1G | the stored outputs before the rerun; keep |
| `residual_coupling` | 968K | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `residual_coupling_check3ch` | 652K | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `rpe_mock` | 804K | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `rpe_psth` | 11M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `rpe_rachel` | 12M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `rpe_section` | 1.8M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `s4` | 594M | S-4 trial table (trials, signals, windows) |
| `s4b` | 572M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `s9` | 1.4M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `signal_correlation` | 2.8M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `signal_correlation_stored_window` | 2.8M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `tail_deck` | 3.6M | tail working deck |
| `task_regression` | 35M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |
| `transients` | 3.5M | port or working output from before 2026-12-15 (see docs/dane_ports, docs/dane_movement_plan.md) |

## Added 2026-12-17 after I-9

| branch | tip | merged into `remote/dane-movement` as | state |
|---|---|---|---|
| `remote/dane-r-figplan-analyses` | `cb5bb54` | `c32e77a` | on GitHub; Claude-created; may be deleted after review |
| `remote/dane-r-check-figplan` | `97a0c40` | via `bc5ba3f` on the branch above, then `c32e77a` | on GitHub; Claude-created; may be deleted after review |

Scratch: `r_figplan` (builder outputs and fix round; new tables identical in `reorg`), `reorg_before_i9_2026-12-17` (186 MB,
stage 4 and 6 supporting tables before the I-9 rerun).

## Added 2026-12-17 after I-10

| branch | tip | merged into `remote/dane-movement` as | state |
|---|---|---|---|
| `remote/dane-r-tail-movement` | `645247f` | `6f19b58` | on GitHub; Claude-created; may be deleted after review |
| `remote/dane-r-check-tail-movement` | `8c6f778` | via `e6d1710` on the branch above, then `6f19b58` | on GitHub; Claude-created; may be deleted after review |

Scratch: `r_tail_movement` (14 MB; builder outputs, with the outputs before the fix round in `before_fix_e6224ad/`; tables
identical in `reorg`), `r_check_tail_movement` (83 MB, the checker's tables), `reorg_before_i10_2026-12-17` (`tail_counts.csv`
and `settings.json` of `supp_tail` before the I-10 rerun).
