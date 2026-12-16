"""Checker prep: pair sessions and roles (uses the builder's select/load only to read data)."""
import os, sys, pickle, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "/root/capsule/.claude/worktrees/agent-a319c68ec54405839/code/dane")
import numpy as np, pandas as pd
from analysis import encoding_model as em
s = em.Settings()
t = time.time()
sel = em.select(s)
print("select", time.time() - t)
pairs = sel["pairs"]
print(pairs.head(), len(pairs))
recs = pickle.load(open("/root/capsule/scratch/dane/r_reverse_model/encoding_model/cache/records_session_da1de8da.pkl", "rb"))
print(len(recs))
r = recs[0]
for k, v in r.items():
    print(k, type(v), getattr(v, 'shape', None) if not isinstance(v, dict) else list(v)[:5])
pairs.to_csv("/root/capsule/scratch/dane/r_check_reverse/pairs.csv", index=False)
