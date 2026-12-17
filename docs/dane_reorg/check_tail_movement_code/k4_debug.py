import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k4.py')).read().split("rows_an = pd.read_parquet")[0])
subj = ip.subject.unique()[0]
d = ip[ip.subject == subj].sort_values(['session', 'site', 'trial']).reset_index(drop=True)
codes = pd.factorize(d.site + '|' + d.session)[0]
y = demean(d.pre.to_numpy(), codes)[:, 0]; pf = demean(d.pred_fir.to_numpy(), codes)[:, 0]
print(subj, len(d), 'corr(y,pf)', np.corrcoef(y, pf)[0, 1], 'slope', (y @ pf) / (pf @ pf), 'var y', y.var(), 'var pf', pf.var())
print('obs vs pre max abs diff', np.abs(d.obs - d.pre).max())
MA, MF = block(d.session.to_numpy(), d.trial.to_numpy(), 'A'), block(d.session.to_numpy(), d.trial.to_numpy(), 'F')
print('MA means', MA.mean(0).round(3)); print('MF means', MF.mean(0).round(3))
MAd = demean(MA, codes)
A = np.column_stack([MAd, pf])
b = np.linalg.lstsq(A, y, rcond=None)[0]
print('OLS MA + pf: coef pf', b[-1], 'weights', b[:-1].round(3))
