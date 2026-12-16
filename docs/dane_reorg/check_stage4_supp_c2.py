"""Check 2: is "the minimum does not follow the tail" an artefact of taking a minimum of a noisy, low-passed trace?

Simulation on the real data. DA REWARDED trials (no dip) get a fixed additive dip added: the per-mouse mean
(unrewarded - rewarded) trace over 0-2 s (cut at the next go cue as recorded). Then the same procedure as check 1
(minimum, dip mean, quintile bins of the held-out tail within mouse, slopes, session -> site -> mouse and trial-level
within-session regression). The additive prediction under the same procedure is the slope of the simulated trace at its
minimum lags. Also: (B) translation equivariance (add 0.79 x (tail - mean) to the real unrewarded traces and recompute),
and (C) a hard floor: simulated traces clipped at the real data's mean minimum.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

s5, Z, D, P, n_all = load()
da_ix = np.where(s5.region.to_numpy() == "latNAcc")[0]
s5 = s5.iloc[da_ix].reset_index(drop=True)
Z = Z[da_ix].astype(float)
s5 = s5[s5[["preout", "tail_win", "pre"]].notna().all(1)]
Z = Z[s5.index.to_numpy()]
s5 = s5.reset_index(drop=True)
print("DA rows", len(s5), "mice", s5.subject.nunique())
rew = s5.rewarded.to_numpy(bool)

# per-mouse mean difference trace
delta = {}
for m, ix in s5.groupby("subject").indices.items():
    u = np.nanmean(Z[ix][~rew[ix]], 0)
    r = np.nanmean(Z[ix][rew[ix]], 0)
    delta[m] = u - r
print("mean unrewarded-minus-rewarded trace over mice (0, 0.5, 1, 1.5, 1.95 s):",
      np.round(np.mean([d[[0, 10, 20, 30, 39]] for d in delta.values()], 0), 2))


def run(Zs, rows, label):
    """slopes of before / minimum / dip on tail for the given traces (rows: frame with tail_win, subject, site, ses_idx)."""
    mn, mx, dip, anyf = measures(Zs)
    x = rows.assign(minimum=mn, dip=dip, anyf=anyf)
    x = x[x.anyf].copy()
    x["bin"] = x.groupby("subject")["tail_win"].transform(lambda v: qbin(v, 5))
    out = {}
    for name, col in (("before", "preout"), ("minimum", "minimum"), ("dip", "dip")):
        sb, sc = {}, {}
        for m, g in x.groupby("subject"):
            b2 = g.groupby(["bin", "site", "ses_idx"])[["tail_win", col]].mean().groupby(["bin", "site"]).mean().groupby("bin").mean()
            sb[m] = slope(b2.tail_win.to_numpy(), b2[col].to_numpy())
        for (m, site, ses), g in x.groupby(["subject", "site", "ses_idx"]):
            if len(g) < 20:
                continue
            A = np.column_stack([np.ones(len(g)), g.tail_win, g.trial_frac])
            sc[(m, site, ses)] = np.linalg.lstsq(A, g[col].to_numpy(float), rcond=None)[0][1]
        scm = pd.Series(sc).groupby(level=[0, 1]).mean().groupby(level=0).mean()
        sb = pd.Series(sb)
        out[name] = dict(label=label, measure=name, bins_mean=sb.mean(), bins_pos=int((sb > 0).sum()), bins_p0=wil(sb),
                         trial_mean=scm.mean(), trial_pos=int((scm > 0).sum()), trial_p0=wil(scm), mice=len(sb))
    return out


rows_out = []
# real unrewarded trials (reference)
u = ~rew
r0 = run(Z[u], s5[u].reset_index(drop=True), "REAL unrewarded")
rows_out += list(r0.values())
# A: rewarded + delta
Zr = Z[rew] + np.vstack([delta[m][None, :] for m in s5.subject[rew]])
rr = s5[rew].reset_index(drop=True)
rA = run(Zr, rr, "SIM A: rewarded + mean (U-R) dip")
rows_out += list(rA.values())
# real rewarded trials, for reference of the slopes of the trace at the minimum lags
rR = run(Z[rew], rr, "REAL rewarded (no dip)")
rows_out += list(rR.values())
# slope of simulated trace at each lag (trial regression), to see what the additive prediction is lag by lag
lagslope = []
for j in range(len(LAGS)):
    v = Zr[:, j]
    sc = {}
    for (m, site, ses), g in rr.groupby(["subject", "site", "ses_idx"]):
        if len(g) < 20:
            continue
        y = v[g.index.to_numpy()]
        ok = np.isfinite(y)
        if ok.sum() < 15:
            continue
        A = np.column_stack([np.ones(ok.sum()), g.tail_win.to_numpy()[ok], g.trial_frac.to_numpy()[ok]])
        sc[(m, site, ses)] = np.linalg.lstsq(A, y[ok], rcond=None)[0][1]
    lagslope.append(pd.Series(sc).groupby(level=[0, 1]).mean().groupby(level=0).mean().mean())
lagslope = np.array(lagslope)
print("sim A: tail slope of the simulated trace by lag (0, .5, 1, 1.5, 1.95 s):", np.round(lagslope[[0, 10, 20, 30, 39]], 2),
      "; mean over 0.7-1.2 s", round(lagslope[DIP].mean(), 2))
# B: translation equivariance on real unrewarded traces
tw = s5.tail_win.to_numpy()
tc = tw - s5.groupby("subject").tail_win.transform("mean").to_numpy()
rB = run(Z[u] + 0.79 * tc[u][:, None], s5[u].reset_index(drop=True).assign(preout=s5.preout[u].to_numpy() + 0.79 * tc[u]), "SIM B: real unrewarded + 0.79 x tail")
rows_out += list(rB.values())
# C: hard floor: simulated A traces clipped at the real mean minimum
fl = np.nanmean(measures(Z[u])[0])
rC = run(np.maximum(Zr, fl), rr, f"SIM C: A clipped at {fl:.2f}")
rows_out += list(rC.values())
R = pd.DataFrame(rows_out)
R.to_csv(OUT + "/c2_sim.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
