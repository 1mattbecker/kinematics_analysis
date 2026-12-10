"""Figure script: task-aligned DA and NE by outcome and by RPE group, and their trial-by-trial
coupling (response size, go-cue peak latency), one figure per window (M-7, fip_15).

Run from ``code/``:  python -m fig.fig_task_responses
"""
from analysis import task_responses as tr

DATA_DIR = "/data/DANE_bilateral/"
TABLE_DIR = "/scratch/dane/s4/trial_table"

if __name__ == "__main__":
    tr.main(DATA_DIR, out_dir="/results", table_dir=TABLE_DIR)
