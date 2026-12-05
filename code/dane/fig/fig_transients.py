"""Figure script: large DA and NE transients, shared vs solo, and ME around them.

Run from ``code/``:  python -m fig.fig_transients
"""
from analysis import transients as tr

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    tr.main(DATA_DIR, me_root=ME_ROOT, out_dir="/results")
