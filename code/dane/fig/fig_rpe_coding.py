"""Figure script: outcome and RPE terms of DA, NE and ME, DA-NE trial coupling beyond them,
pre-cue baselines vs value, and the RPE terms with ME as a covariate (M-7).

Run from ``code/``:  python -m fig.fig_rpe_coding
"""
from analysis import rpe_coding as rpc

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    rpc.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results")
