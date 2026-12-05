"""Figure script: DA-NE correlation with the task and ME removed, by timescale, and the
correlation of the ME-predicted parts (M-6).

Run from ``code/``:  python -m fig.fig_residual_coupling
"""
from analysis import residual_coupling as rc

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    rc.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results")
