"""Figure script: M-10 step 2, RPE coding of DA, NE and ME within outcome on trials matched for
post-outcome ME and licks (to the next cue), with pre-cue and pre-outcome baselines.

Run from ``code/``:  python -m fig.fig_lick_matched_outcome_step2
"""
from analysis import lick_matched_outcome_step2 as lmo2

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    lmo2.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results/m10_step2")
