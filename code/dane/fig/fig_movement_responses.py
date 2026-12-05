"""Final figure script: DA, NE and ME at ME onsets and at four movement types (M-2).

Run from ``code/``:  python -m fig.fig_movement_responses

Pair rule (same-side latNAcc DA + PL NE), sessions with usable bottom-camera ME.
This will be renamed as 'figX' once we confirm the figures.
"""
from analysis import movement_responses as mr

DATA_DIR = "/data/DANE_bilateral/"
ME_ROOT = "/data/fip_motion_energy_aligned"

if __name__ == "__main__":
    mr.main(DATA_DIR, out_dir="/results", me_root=ME_ROOT)
