# code/dane — DA/NE paper modules (staging area)

Mirror of `da-ne-paper-figures/code/` (`shared/`, `analysis/`, `fig/`), built here first and
copied there when a module is ready. Plan, status and ownership rules: `docs/dane_movement_plan.md`.
That repo's conventions: `UPSTREAM_CLAUDE.md`.

Run from this folder, as modules:

    cd code/dane
    python -m analysis.movement_responses --data-dir /root/capsule/data/DANE_bilateral/ \
        --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane
