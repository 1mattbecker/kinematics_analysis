"""Final figure script: calls the analysis module with the paper's settings.

Run from ``code/``:  python -m fig.fig_signal_correlation

This will be renamed as 'figX' once we confirm the figures
"""
from analysis import signal_correlation as sc

DATA_DIR = "/data/DANE_bilateral/"

if __name__ == "__main__":
    sc.main(DATA_DIR, out_dir="/results")
