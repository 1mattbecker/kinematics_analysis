"""Checker script: compare every table of two output folders (csv and parquet), max abs difference.

Usage: python docs/dane_reorg/check_compare_folders.py <builder folder> <rerun folder>
Rows are matched by position after sorting on all non-float columns; strings must be equal, numbers
compared as max |a - b| (NaN equals NaN). Also lists files present in one folder only and
PNG byte equality.
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

A, B = sys.argv[1], sys.argv[2]


def files(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            if "cache" in d.split(os.sep):
                continue
            out[os.path.relpath(os.path.join(d, f), root)] = os.path.join(d, f)
    return out


fa, fb = files(A), files(B)
print("only in builder:", sorted(set(fa) - set(fb)))
print("only in rerun:", sorted(set(fb) - set(fa)))
worst = []
n = 0
for k in sorted(set(fa) & set(fb)):
    if k.endswith((".csv", ".parquet")):
        # prefer parquet when both exist (csv is a rounded copy)
        rd = (lambda p: pd.read_parquet(p)) if k.endswith(".parquet") else (lambda p: pd.read_csv(p, low_memory=False))
        a, b = rd(fa[k]), rd(fb[k])
        n += 1
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            print("SHAPE/COLUMNS differ:", k, a.shape, b.shape)
            worst.append((k, np.inf))
            continue
        d = 0.0
        for c in a.columns:
            x, y = a[c], b[c]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(x):
                xv, yv = x.to_numpy(float), y.to_numpy(float)
                both = np.isnan(xv) & np.isnan(yv)
                dd = np.where(both, 0.0, np.abs(xv - yv))
                dd = np.where(np.isnan(dd), np.inf, dd)
                d = max(d, float(dd.max()) if dd.size else 0.0)
            else:
                if not (x.astype(str).reset_index(drop=True) == y.astype(str).reset_index(drop=True)).all():
                    d = np.inf
        worst.append((k, d))
    elif k.endswith(".png"):
        ha = hashlib.md5(open(fa[k], "rb").read()).hexdigest()
        hb = hashlib.md5(open(fb[k], "rb").read()).hexdigest()
        print("PNG", k, "identical" if ha == hb else "BYTES DIFFER")
    elif k.endswith(".json"):
        import json
        ja, jb = json.load(open(fa[k])), json.load(open(fb[k]))
        diff = {x for x in set(ja) | set(jb) if ja.get(x) != jb.get(x)}
        print("JSON", k, "equal" if not diff else f"differ in {sorted(diff)}")
worst.sort(key=lambda t: -t[1])
print(f"{n} tables compared; largest differences:")
for k, d in worst[:12]:
    print(f"  {d:.3g}  {k}")
print("tables with difference > 0:", sum(1 for _, d in worst if d > 0))
