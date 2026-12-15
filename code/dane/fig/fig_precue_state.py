"""Stage 6 figures: what sets the level of DA, NE and movement before the go cue.

Runs ``analysis.precue_state.main`` with the agreed defaults and writes
``<OUT>/precue_state/`` (tables, fig*.png, settings.json); then ``analysis.precue_state_supp``
reads those tables. Run from ``code/dane``: ``python -m fig.fig_precue_state``.
"""
from analysis.precue_state import Settings, main
from analysis.precue_state_supp import main as main_supp

OUT = "/root/capsule/scratch/dane/reorg"

if __name__ == "__main__":
    main(out_dir=OUT, settings=Settings(), n_jobs=4)
    main_supp(out_dir=OUT)
