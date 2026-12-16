"""Check 8: every CSV the builder's run and the stored stage-3 output share, compared in full (values, NaN
pattern, string columns), read only. Also which stored files the run did not write."""
import os
import numpy as np
import pandas as pd

OLD = "/root/capsule/scratch/dane/reorg/encoding_model"
NEW = "/root/capsule/scratch/dane/r_reverse_model/encoding_model"
rows = []
old_files = sorted(f for f in os.listdir(OLD) if f.endswith(".csv"))
new_files = set(os.listdir(NEW))
for f in old_files:
    if f not in new_files:
        rows.append(dict(table=f, status="not written by the A-3/A-4 run"))
        continue
    a, b = pd.read_csv(f"{OLD}/{f}"), pd.read_csv(f"{NEW}/{f}")
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        rows.append(dict(table=f, status=f"shape/columns differ {a.shape} vs {b.shape}"))
        continue
    num = [c for c in a if pd.api.types.is_numeric_dtype(a[c])]
    nan_mismatch = int((a[num].isna().to_numpy() != b[num].isna().to_numpy()).sum())
    d = np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float))) if num else 0.0
    obj = [c for c in a if c not in num]
    str_mismatch = int(sum((a[c].fillna("") != b[c].fillna("")).sum() for c in obj))
    rows.append(dict(table=f, status="compared", rows=len(a), numeric_cols=len(num), max_abs_diff=d,
                     nan_pattern_mismatches=nan_mismatch, string_mismatches=str_mismatch))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.to_string(index=False))
out.to_csv("/root/capsule/scratch/dane/r_check_reverse/check8_equivalence.csv", index=False)
