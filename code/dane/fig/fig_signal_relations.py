"""Stage 2 figures: how DA, NE and movement relate (main + supporting entry points).

Run from ``code/dane``:  python -m fig.fig_signal_relations [OUT_DIR]
Recomputes the tables (``main``) and writes PNGs under OUT_DIR/signal_relations[/supp].
"""
import sys

from analysis import signal_relations as sr
from analysis import signal_relations_supp as sp

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else sr.OUT_DIR
    sr.main(out_dir=out, n_jobs=4)
    sp.main(out_dir=out, n_jobs=4)
