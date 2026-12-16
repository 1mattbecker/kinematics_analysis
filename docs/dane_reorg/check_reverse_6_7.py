"""Checks 6 and 7: DA vs NE fairness in the reverse model (reliability, SNR degradation, between trials only,
lick-free, residualised signals) on all 106 pair sessions; shift null recomputed on 6 sessions."""
import sys, time, zlib
sys.path.insert(0, "/root/capsule/.claude/worktrees/agent-a319c68ec54405839/docs/dane_reorg")
from check_reverse_lib import *
from check_reverse_4_5 import my_sets
import scipy.signal as sps
import multiprocessing as mp

pairs = pd.read_csv(f"{OUT}/pairs.csv")
RECS = None
RATIOS = (1.0, 4.0, 9.0)


def lp_noise(rng, n):
    sos = sps.butter(2, 3.0, btype="low", fs=FS, output="sos")
    x = sps.sosfiltfilt(sos, rng.standard_normal(n))
    return x / x.std()


def metrics(cv, g):
    c = lambda t: cols_of(g, t)
    base, wd, wn, full = cv.r2(c(["E", "L"])), cv.r2(c(["E", "L", "D"])), cv.r2(c(["E", "L", "N"])), cv.r2(c(["E", "L", "D", "N"]))
    return dict(base=base, DA_add=wd - base, NE_add=wn - base, DA_last=full - wn, NE_last=full - wd, full=full)


def job(ses):
    rec = RECS[ses]
    row = pairs[pairs.ses_idx == ses].iloc[0]
    licks = em.filtered_licks(rec, SET)
    n = rec["n"]
    X, g = session_design(rec, (row["da"], row["ne"]), licks)
    y = rec["me"].astype(float)
    res = dict(session=ses, subject=rec["subject"])
    # --- reliability (i)
    for lab, ch in (("DA", row["da"]), ("NE", row["ne"])):
        x = np.nan_to_num(rec["z"][ch])
        x = x - x.mean()
        res[f"{lab}_lag1_ac"] = float((x[1:] * x[:-1]).mean() / x.var())
        f, P = sps.welch(x, fs=FS, nperseg=1024)
        tot = np.trapezoid(P, f)
        res[f"{lab}_frac_var_1_3Hz"] = float(np.trapezoid(P[(f >= 1) & (f <= 3)], f[(f >= 1) & (f <= 3)]) / tot)
        res[f"{lab}_rough"] = float(np.var(np.diff(x, 2)) / (6 * x.var()))   # 2nd-difference power / white-noise equivalent
        # odd/even half reliability of the 5-second window means (slow components)
        w = (n // 100) * 100
        m = x[:w].reshape(-1, 100).mean(1)
    # --- configurations
    between, intrial, valid, t = my_sets(rec)
    valid80 = np.zeros(n, bool)
    valid80[80:n - 80] = True
    lk = grid_idx(licks, rec["t0"], n)
    lick_near = np.zeros(n, bool)
    for i in lk:
        lick_near[max(0, i - 20):min(n, i + 80)] = True       # a lick in [t-4 s, t+1 s] touches the sample
    cfgs = {"all": None, "between": between & valid80, "lickfree": ~lick_near & valid80,
            "between_lickfree": between & valid80 & ~lick_near}
    for name, rows in cfgs.items():
        cv = CV(X, y, rows=rows)
        m = metrics(cv, g)
        res.update({f"{name}__{k}": v for k, v in m.items()})
        res[f"{name}__n"] = int(n if rows is None else rows.sum())
    # --- signals residualised on E+L
    XEL = X[:, cols_of(g, ["E", "L"])]
    A = XEL.T @ XEL + RIDGE * np.eye(XEL.shape[1])
    Xr = X.copy()
    for tok, ch in (("D", row["da"]), ("N", row["ne"])):
        s = np.nan_to_num(rec["z"][ch])
        r = s - XEL @ np.linalg.solve(A, XEL.T @ s)
        res[f"resid_frac_{tok}"] = float(r.var() / s.var())
        Xr[:, g[tok]] = lagged(r)
    m = metrics(CV(Xr, y), g)
    res.update({f"resid__{k}": v for k, v in m.items()})
    # --- degrade NE with low-passed noise: noise power = ratio x NE power
    rng = np.random.default_rng([5, zlib.crc32(ses.encode())])
    ne = np.nan_to_num(rec["z"][row["ne"]])
    for r_ in RATIOS:
        Xd = X.copy()
        Xd[:, g["N"]] = lagged(ne + np.sqrt(r_) * ne.std() * lp_noise(rng, n))
        cvd = CV(Xd, y); m = metrics(cvd, g)
        res[f"NEdeg{r_}__NE_last"] = m["NE_last"]
        res[f"NEdeg{r_}__NE_alone"] = cvd.r2(cols_of(g, ["N"]))
    # --- DA degraded the same way (for the symmetric view) is pointless (DA already ~0); instead DA alone and added to base
    # --- shift null (check 7): my own shifts of the tested signal only, >= 60 s circular
    lo = 1200
    rng = np.random.default_rng([9, zlib.crc32(ses.encode())])
    cv0 = CV(X, y)
    base = cv0.r2(cols_of(g, ["E", "L"]))
    wd = cv0.r2(cols_of(g, ["E", "L", "D"]))
    wn = cv0.r2(cols_of(g, ["E", "L", "N"]))
    full = cv0.r2(cols_of(g, ["E", "L", "D", "N"]))
    for tok, ch, other in (("D", row["da"], wn), ("N", row["ne"], wd)):
        vals, vadd = [], []
        for sh in rng.integers(lo, n - lo, 10):
            Xs = X.copy()
            Xs[:, g[tok]] = lagged(np.roll(np.nan_to_num(rec["z"][ch]), sh))
            cs = CV(Xs, y)
            f2 = cs.r2(cols_of(g, ["E", "L", "D", "N"]))
            vals.append(f2 - other)
            vadd.append(cs.r2(cols_of(g, ["E", "L", tok])) - base)
        lab = "DA" if tok == "D" else "NE"
        res[f"{lab}_last_obs"] = full - other
        res[f"{lab}_last_null_med"] = float(np.median(vals))
        res[f"{lab}_last_null_max"] = float(np.max(vals))
        res[f"{lab}_add_null_med"] = float(np.median(vadd))
    return res


if __name__ == "__main__":
    RECS = load_recs()
    ses = list(pairs.ses_idx)
    t = time.time()
    with mp.get_context("fork").Pool(16) as p:
        out = p.map(job, ses, chunksize=1)
    df = pd.DataFrame(out)
    df.to_csv(f"{OUT}/check6_7_sessions.csv", index=False)
    print("time", time.time() - t)
