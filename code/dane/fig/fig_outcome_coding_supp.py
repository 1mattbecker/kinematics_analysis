"""Stage 4 supporting figures: RPE decoding from DA, NE and ME (M-11).

Runs ``analysis.outcome_coding_supp.main`` with the defaults and writes
``<OUT>/outcome_coding/supp/`` (tables, supp_*.png, settings.json, run_info.json). Run from
``code/dane``: ``python -m fig.fig_outcome_coding_supp``.
"""
from analysis.outcome_coding_supp import Settings, main

OUT = "/root/capsule/scratch/dane/reorg"

if __name__ == "__main__":
    main(out_dir=OUT, settings=Settings(), n_jobs=4)
