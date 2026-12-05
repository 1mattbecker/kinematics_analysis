"""Final figure script: calls the analysis module with the paper's settings.

Run from ``code/``:  python -m fig.fig_psth_by_subject_and_group

This will be renamed as 'figX' once we confirm the figures
"""
from analysis import psth_by_subject_and_group as pn

DATA_DIR = "/data/DANE_bilateral/"

if __name__ == "__main__":
    pn.main(DATA_DIR, out_dir="/results")
