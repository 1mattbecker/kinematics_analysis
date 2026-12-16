"""Weights of the C2-like fit (no reward in 30 s, all movement, no reward term; subset-demeaned, full-data fit per mouse),
mean over mice, to compare with the stage's t10_c_weights.csv (C2 30 s)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k4.py')).read().split("rows_an = pd.read_parquet")[0])
W = []
for subj, d in ip.groupby('subject'):
    d = d.sort_values(['session', 'site', 'trial']).reset_index(drop=True)
    m = d.since_reward.to_numpy() > 30
    d = d[m].reset_index(drop=True)
    codes = pd.factorize(d.site + '|' + d.session)[0]
    MA = demean(block(d.session.to_numpy(), d.trial.to_numpy(), 'A'), codes)
    y = demean(d.pre.to_numpy(), codes)[:, 0]
    tr = demean(d.trial.to_numpy(float), codes)[:, 0]
    A = np.column_stack([MA, tr])
    G = A.T @ A; dd = np.diag(G).copy()
    b = np.linalg.solve(G + 1e-4 * np.diag(np.where(dd > 0, dd, 1e-12)) + 1e-12 * np.eye(len(dd)), A.T @ y)
    W.append(b[:16])
W = np.array(W)
print('mine C2-like (30 s) weights licks', W[:, :8].mean(0).round(4))
print('mine C2-like (30 s) weights ME   ', W[:, 8:].mean(0).round(4))
print('stage     licks  0.0147 -0.0408 -0.0017 0.0140 0.0071 0.0009 -0.0029 0.0015')
print('stage     ME    -0.0560  0.0653  0.0119 0.0066 0.0023 -0.0060 0.0047 -0.0067')
