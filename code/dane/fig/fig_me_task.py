"""Figure script: motion energy against the task (M-1): clock check, ME by outcome (the Fig 1
ME panel is ``summary_bottom``), pre-cue ME vs Q_chosen.

Run from ``code/``:  python -m fig.fig_me_task

Every session in the ME table with trial tables in the asset; each camera that passes the ME screen.
"""
from analysis import me_task as mt

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    mt.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results", n_jobs=6)
