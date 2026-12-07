"""Figure script: pre-cue DA and NE vs the next first-lick RT, reward history -> pre-cue level
-> RT, the go-cue response on slow trials, and the pre-cue ME / time-since-outcome controls
(M-12).

Run from ``code/``:  python -m fig.fig_precue_state
"""
from analysis import precue_state as pcs

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    pcs.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results")
