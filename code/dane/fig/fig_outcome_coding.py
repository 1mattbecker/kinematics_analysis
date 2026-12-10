"""Stage 4 figures: outcome, value and RPE coding of DA and NE with movement.

Runs ``analysis.outcome_coding.main`` with the agreed defaults and writes
``<OUT>/outcome_coding/`` (tables, fig*.png, settings.json). Run from ``code/dane``:
``python -m fig.fig_outcome_coding``.
"""
from analysis.outcome_coding import Settings, main

OUT = "/root/capsule/scratch/dane/reorg"

if __name__ == "__main__":
    main(out_dir=OUT, settings=Settings(), n_jobs=4)
