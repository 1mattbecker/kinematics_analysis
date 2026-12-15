# Prompt for a Claude session on the Code Ocean workstation: tables for the new figure panels

Paste everything below the line into a new Claude session started in `/root/capsule`.

---

You are working in the Code Ocean capsule of `github.com/1mattbecker/kinematics_analysis`, in `/root/capsule`.
The task has two parts. Part A takes a few minutes and unblocks figure drawing on Matt's Mac; do it first and
report before starting Part B.

## Read first

1. `CLAUDE.md` (repo rules; branch rules; never `git commit -a`; nothing in `environment/` or `.codeocean/`).
2. `git fetch origin && git switch remote/dane-figure-plan` (it tracks `origin/remote/dane-figure-plan`).
3. `docs/dane_results/figure_plan_draft.md`: the figure plan. The panels you compute are marked **new** there
   (Fig 3d, 4b, 6c, 6d, 7c and the omission floor test in "Section 3 gaps", item 3).
4. `code/dane/README.md`, `code/dane/fig/wip_2026_12_14/README.md` and `REFACTOR_PLAN.md`.
5. `docs/dane_results/stage3_encoding_model.md` §5, `stage4_outcome_coding.md` §2 and §4,
   `stage6_precue_state.md` §5: the methods you reuse.

Python is `/opt/conda/bin/python`, run from `code/dane`.

## Part A: pack the stored tables for download

The figures are drawn on Matt's Mac from the stored tables. Make one archive:

```bash
cd /root/capsule/scratch/dane
du -shc reorg s4b/trial_traces.npy s4b/trial_traces_keys.parquet tail_deck rpe_rachel rpe_mock rpe_psth m9/cache/records.pkl
tar czf /root/capsule/scratch/dane_tables.tar.gz reorg s4b/trial_traces.npy s4b/trial_traces_keys.parquet \
    tail_deck rpe_rachel rpe_mock rpe_psth m9/cache/records.pkl
ls -lh /root/capsule/scratch/dane_tables.tar.gz
```

Report the size of each item and of the archive. If the archive is above 3 GB, report which items are large and
stop for Matt's decision before leaving anything out. Change nothing in those folders.

## Part B: six new panels, as tables

Each panel is a table that a figure script reads. You compute the tables; the paper figures are drawn elsewhere
in one style, so the tables matter more than your plots.

### Rules

- Do not edit the stage modules in `code/dane/analysis/` or anything in `code/dane/shared/`. Import from them.
  New code goes in `code/dane/fig/paper_2026_12/`, one file per panel (`panel_3d.py`, `panel_4b.py`, …), each
  with a `main()` and a module docstring that states inputs, rows used, and outputs.
- Reuse before writing: the kernel prediction is in `fig/wip_2026_12_14/rpe_psth.py` (`kernel_cue`) and
  `shared/movement_kernel.py`; the held-out tail per trial is in stage 6 `s5_rows.parquet` (`tail_cue`) and
  `impulse_preds.parquet`; trial selection, baselines and RPE bins are in `analysis/outcome_coding.py` and
  `fig/wip_2026_12_14/rpe_rachel_psth.py`. Use the same trial rows as the stage a panel belongs to, and say
  which.
- The mouse is the unit: trials → session → site → mouse. One row per mouse and condition in every summary
  table; traces as mouse means with the mouse-level table kept. Tests are Wilcoxon signed-rank over mice.
- n is the largest set each question allows (DA panels use all 15 DA mice; NE panels the NE mice with usable
  motion energy where a panel needs it). Every table carries a `counts` companion: mice, sites, sessions,
  trials per condition, and what was excluded and why.
- No controls or variants beyond what is listed. If something looks wrong or a choice is open, write it in
  the report and pick the simplest option.
- Outputs go to `/root/capsule/scratch/dane/paper_panels/<panel>/`: `traces.parquet` or `summary.csv`
  (tidy, long format, columns named in plain words), `counts.csv`, and one quick-look PNG. No styling work on
  the PNG.
- Long runs: say what you start and roughly how long it takes. Do not rerun a stage from the raw data; if a
  panel needs that, stop and report.

### The panels

1. **Fig 3d. Go-cue-aligned NE and DA, observed against the between-trial movement model.** The kernel
   (motion energy + lick rate) is fitted on time between trials (stage 3 §5, default fit set), then applied
   to motion energy and licking around the go cue. Table: time −2…6 s at 20 Hz; signal (NE, DA); trace
   (observed, predicted, observed − predicted); mouse. Rewarded and unrewarded trials separately and pooled.
   Signals as recorded (z), no baseline subtracted.
2. **Fig 4b. Outcome-aligned DA and NE out to 20 s.** Rewarded against unrewarded, each trial cut at the next
   go cue (samples after it are missing, not zero), same trial rows as `t0_post_outcome` in
   `fig_tail_deck.py`, which gives lick rate and motion energy the same way. Table: time −2…20 s; signal (DA,
   NE, lick rate, ME); outcome; mouse; plus the number of trials still contributing at each time point.
   As recorded (z), no baseline subtracted.
3. **Fig 6c. Lick rate and motion energy by RPE bin, choice-aligned.** The same six RPE bins and trial rows as
   the NE traces in `rpe_rachel_psth.py` (drawn by `_psth_row("PL")` in `fig_rpe_mock.py`), so the panel sits under those traces.
   Table: time; measure (lick rate, ME); RPE bin (with its outcome and mean RPE); mouse.
4. **Fig 6d. The movement control shown on traces.** Choice-aligned NE for the highest and the lowest RPE bin
   within rewarded trials (and the same within unrewarded): observed, the between-trial movement model's
   prediction, and the remainder. Table: time; outcome; bin (low, high); trace (observed, predicted,
   remainder); mouse. NE mice with usable motion energy. As recorded.
5. **Fig 7c. Reward tail by RPE bin.** For the six RPE bins of panel 7a (`_psth_row("latNAcc")` in `fig_rpe_mock.py`): mean pre-cue DA, and the mean
   held-out tail prediction at the go cue (`tail_cue`) for the same trials. Table: RPE bin; outcome; mean RPE;
   pre-cue DA; tail prediction; mouse. Also NE, same columns.
6. **Omission floor test.** Unrewarded trials, DA. Per trial: the tail-predicted level at the outcome time
   (held-out), and the minimum of DA 0–2 s after the outcome, as recorded. Per mouse, bin trials by the
   tail-predicted level (quintiles within mouse) and give the mean minimum and the mean drop (minimum − level
   just before the outcome) per bin. Two readings to separate: the minimum is the same in every bin (a common
   floor), or the drop is the same in every bin (a fixed response added to the tail). Table: mouse; bin; mean
   tail-predicted level; mean level before the outcome; mean minimum; mean drop; trials. Then the same binned
   by Q chosen terciles within tail-level tercile, so RPE and starting level are not the same axis. Same for
   ME 0–2 s mean in place of the DA minimum.

### When done

- One report, `docs/dane_results/new_panels_report.md`: per panel, what was computed, rows used, n, the main
  numbers with their table and column, anything that disagrees with the plan or the stage documents, and open
  choices. Plain words; state results, not their importance.
- Pack the tables: `tar czf /root/capsule/scratch/dane_paper_panels.tar.gz -C /root/capsule/scratch/dane paper_panels`.
- Commit only the new files by name (`code/dane/fig/paper_2026_12/*.py`, the report) to
  `remote/dane-figure-plan` and push that branch. No force-push, no rebase, nothing to `main` or `wild`.
