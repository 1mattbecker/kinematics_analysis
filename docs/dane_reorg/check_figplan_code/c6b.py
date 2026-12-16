"""Check 6b: in the four tables that differ, which rows differ (should be lick-rate rows only), and the 6c lick contrast."""
import numpy as np, pandas as pd
from c6 import B4, R4, B6, R6, rd
pd.set_option('display.width', 250)
for B, R, f in [(B4, R4, 'p6c_summary.csv'), (B4, R4, 'p6c_tests.csv'), (B4, R4, 'p6c_traces.parquet'),
                (B6, R6, 't5_bins.csv'), (B6, R6, 't5_survivor.csv'), (B6, R6, 't5_traces.csv')]:
    a, b = rd(B + f), rd(R + f)
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
    dif = pd.Series(False, index=a.index)
    for c in num:
        dif |= ~np.isclose(a[c].astype(float), b[c].astype(float), atol=1e-9, equal_nan=True)
    cats = [c for c in a.columns if not pd.api.types.is_numeric_dtype(a[c])]
    print('==', f, 'rows', len(a), 'differing', int(dif.sum()), '| columns:', list(a.columns)[:8])
    for c in cats:
        vc = a[dif][c].value_counts()
        if len(vc) <= 6:
            print('   differing rows by', c, vc.to_dict(), '| all rows:', a[c].value_counts().to_dict() if a[c].nunique() <= 8 else '')
t = rd(B4 + 'p6c_tests.csv')
print(t.round(4).to_string())
t6 = rd(B6 + 't5_p4b_tests.csv') if False else None
