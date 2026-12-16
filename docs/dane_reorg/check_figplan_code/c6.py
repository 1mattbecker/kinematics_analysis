"""Check 6: every table of the builder's stage 4 / stage 6 supporting runs against the stored one (reorg/), own comparison."""
import os, numpy as np, pandas as pd
B4 = '/root/capsule/scratch/dane/r_figplan/stages/outcome_coding/supp/'
R4 = '/root/capsule/scratch/dane/reorg/outcome_coding/supp/'
B6 = '/root/capsule/scratch/dane/r_figplan/stages/precue_state/supp_tail/'
R6 = '/root/capsule/scratch/dane/reorg/precue_state/supp_tail/'


def rd(p):
    return pd.read_parquet(p) if p.endswith('.parquet') else pd.read_csv(p)


def cmp(a, b):
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return f'SHAPE/COLS {a.shape} vs {b.shape}'
    mx, nanmm, other = 0.0, 0, 0
    for c in a.columns:
        x, y = a[c], b[c]
        nanmm += int((x.isna() != y.isna()).sum())
        ok = x.notna() & y.notna()
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if ok.any():
                mx = max(mx, float(np.abs(x[ok].astype(float) - y[ok].astype(float)).max()))
        else:
            other += int((x[ok].astype(str) != y[ok].astype(str)).sum())
    return f'maxdiff {mx:.2e} nanmm {nanmm} other {other}'


for B, R, lab in [(B4, R4, 'stage 4'), (B6, R6, 'stage 6')]:
    same, diff, new, missing = [], [], [], []
    for f in sorted(os.listdir(B)):
        if not (f.endswith('.csv') or f.endswith('.parquet')):
            continue
        if not os.path.exists(R + f):
            new.append(f)
            continue
        r = cmp(rd(B + f), rd(R + f))
        (same if (r.startswith('maxdiff') and r.endswith('other 0') and 'nanmm 0' in r and float(r.split()[1]) < 1e-9) else diff).append((f, r))
    for f in sorted(os.listdir(R)):
        if (f.endswith('.csv') or f.endswith('.parquet')) and not os.path.exists(B + f):
            missing.append(f)
    print(f'== {lab}: identical to 1e-9 incl. NaN pattern: {len(same)}; different: {len(diff)}; new (not in reorg): {len(new)}; in reorg but not in builder run: {len(missing)}')
    for f, r in diff:
        print('  DIFF', f, r)
    print('  new:', new)
    print('  missing:', missing)
