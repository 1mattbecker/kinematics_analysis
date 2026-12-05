"""Compare every CSV table of two signal_correlation runs (e.g. n_jobs=1 before the
parallel change vs n_jobs=6 after). Prints one row per table: shape, max |diff| over the
numeric cells, and whether the non-numeric cells are equal.

    python final_runs_1_m4_identity.py DIR_BEFORE DIR_AFTER
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

before, after = sys.argv[1], sys.argv[2]
rows = []
for p in sorted(glob.glob(os.path.join(before, "*.csv"))):
    name = os.path.basename(p)
    a = pd.read_csv(p)
    b = pd.read_csv(os.path.join(after, name))
    same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
    num = a.select_dtypes("number").columns
    if same_shape:
        x, y = a[num].to_numpy(float), b[num].to_numpy(float)
        nan_same = bool((np.isnan(x) == np.isnan(y)).all())
        d = np.abs(x - y)
        maxdiff = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
        other = [c for c in a.columns if c not in num]
        text_same = bool(a[other].astype(str).equals(b[other].astype(str)))
    else:
        nan_same, maxdiff, text_same = False, np.nan, False
    rows.append(dict(table=name, shape=f"{a.shape[0]}x{a.shape[1]}", same_shape=same_shape,
                     max_abs_diff=maxdiff, nan_pattern_same=nan_same, text_same=text_same))
out = pd.DataFrame(rows)
print(out.to_markdown(index=False))
print("IDENTICAL" if (out.same_shape & out.nan_pattern_same & out.text_same).all()
      and (out.max_abs_diff == 0).all() else "DIFFERENT")
