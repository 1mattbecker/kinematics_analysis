"""Figure script, stage 1: what DA, NE and movement look like (primary and sensitivity sections, then the
supporting ones). Run from ``code/dane/``:  python -m fig.fig_signals_overview

Writes /root/capsule/scratch/dane/reorg/signals_overview/ (and its supp/ folder).
"""
from analysis import signals_overview as so
from analysis import signals_overview_supp as sos

if __name__ == "__main__":
    so.main()
    sos.main()
