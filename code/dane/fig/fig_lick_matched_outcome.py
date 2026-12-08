"""Figure script: RPE coding of DA, NE and ME within outcome, on trials matched across RPE bins
for lick count and bout length (M-10, step 1).

Run from ``code/``:  python -m fig.fig_lick_matched_outcome
"""
from analysis import lick_matched_outcome as lmo

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    lmo.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results", do_traces=True)
