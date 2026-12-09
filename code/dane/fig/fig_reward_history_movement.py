"""Figure script: reward-history kernels and within-outcome RPE slopes of DA, NE and ME, with
and without ME and lick covariates; ME's own kernel (M-8).

Run from ``code/``:  python -m fig.fig_reward_history_movement
"""
from analysis import reward_history_movement as rhm

DATA_DIR = "/data/DANE_bilateral"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    rhm.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results")
