# Prompt for a Claude session on the Code Ocean workstation: rerun the three laptop analyses

Paste everything below the line into a new Claude session started in `/root/capsule`.

---

You are working in the Code Ocean capsule of `github.com/1mattbecker/kinematics_analysis`, in `/root/capsule`.
Three analyses for the DA/NE paper were run only on Matt's Mac, from copies of the stored tables. Rerun them here
on the capsule's own tables and report whether the numbers agree. Do not change any analysis code.

## Read first

1. `CLAUDE.md` (repo rules; never `git commit -a`; nothing in `environment/` or `.codeocean/`; push only
   `remote/dane-*` branches; no force-push).
2. `git fetch origin && git switch remote/dane-figure-plan && git pull --ff-only`.
3. `docs/dane_results/figure_plan_draft.md` sections 12 and 13: what each analysis is and the numbers found.

## Run

Python is `/opt/conda/bin/python`, from `code/dane`. Each takes a few minutes and writes to
`/root/capsule/scratch/dane/paper_panels/<name>/`. Each reads `scratch/dane/reorg/precue_state/s5_rows.parquet`,
`impulse_kernels.csv` and `scratch/dane/m9/cache/records.pkl`; if one is missing, stop and say which.

    /opt/conda/bin/python -m fig.paper_2026_12.panel_ne_partition
    /opt/conda/bin/python -m fig.paper_2026_12.panel_joint
    /opt/conda/bin/python -m fig.paper_2026_12.panel_laterality

## Check against the Mac run

Report each printed `tests` table, and say for each line below whether it matches to the digits given.

- `panel_ne_partition` (47,233 trials, 9 mice), rewarded trials: variance with movement 0.316, with RPE 0.036,
  RPE only 0.0175 (9/9); RPE slopes of response, movement, remainder 0.279, 0.094, 0.184.
- `panel_joint` (110,422 trials, 15 mice): slope of DA on the past-reward level, unrewarded 0.966 / 0.181 / 0.864
  (before, dip, late); rewarded, 5 to 8 s, recorded minus past rewards 0.345 and minus past rewards + this outcome
  0.022; highest minus lowest expected reward 0.119 (14/15).
- `panel_laterality` (DA 110,461 trials, 15 mice, 9 with both sides, 129 sessions with both): left-right
  correlation 0.932 (whole-session trace), 0.900 (level before the go cue), 0.955 (response); left minus right
  `q_slope` -0.038, `rpe_rew` 0.061; contra minus ipsi, 0.5 to 2 s rewarded: 0.173 (all), 0.058 (both sides),
  0.345 (one side).

## Hand back

1. Pack the three output folders: `tar czf /root/capsule/scratch/dane/paper_panels_local3.tgz -C
   /root/capsule/scratch/dane/paper_panels ne_partition joint laterality` and give the path and size.
2. Write the comparison (match / differs, with both numbers where it differs) as a short section at the end of
   `docs/dane_results/new_panels_report.md`, commit that one file (`git add` it by name) and push the branch.
3. If a number differs, do not adjust anything: report the difference and the trial and mouse counts beside it.
