"""Figure script: variance of DA and NE explained by task models, ME and RPE, and the kernels.

Run from ``code/``:  python -m fig.fig_task_regression
"""
from analysis import task_regression as trg

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    trg.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results", n_jobs=6)
