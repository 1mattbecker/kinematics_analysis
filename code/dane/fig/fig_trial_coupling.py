"""Figure script, stage 5: do DA and NE co-vary, trial by trial, beyond task and movement? (every section,
default settings). Run from ``code/dane/``:  python -m fig.fig_trial_coupling

Writes /root/capsule/scratch/dane/reorg/trial_coupling/.
"""
from analysis import trial_coupling as tcp

if __name__ == "__main__":
    tcp.main()
