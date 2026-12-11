"""Figure script, stage 3: how much of DA, NE and their covariance is task and how much is movement.

Run from ``code/dane``:  python -m fig.fig_encoding_model
Writes ``/root/capsule/scratch/dane/reorg/encoding_model/`` (tables, PNGs, settings.json).
"""
from analysis import encoding_model as em

if __name__ == "__main__":
    em.main(out_dir=em.OUT_DIR, settings=em.Settings(), n_jobs=4)
