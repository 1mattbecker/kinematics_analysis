"""Check 4(a): split-half reliability of stage 6's held-out tail, and the disattenuated tail and RPE slopes (DA).

Own re-implementation of stage 6's impulse model for latNAcc (per mouse; the pre-cue level 'obs' of every trial with one
comes from stage 6's stored ``impulse_preds.parquet``; events R/U/N from ``df_trials.parquet``; fir design with the same
knots, per site x session demeaning, trial trend, ridge-lsq, 5 folds by session with default_rng(0)). Validation: my
held-out tail at outcome + 1 s against stored ``tail_win``. Split halves: for each fold the TRAINING sessions are split at
random into two disjoint halves (3 random splits), a kernel is fitted on each, and both predict the held-out sessions.
Reliability: correlation of the two tails over the held-out rows (raw, and within site x session), Spearman-Brown to full
length. Errors-in-variables: on the rows of the unrewarded / rewarded DA regressions (site x session fixed effects,
RPE + trial fraction + tail), the tail's within-session variance is reduced by (1 - reliability) before solving.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_stage4_supp_lib import *  # noqa

DD = "/root/capsule/data/DANE_bilateral"
PRE = "/root/capsule/scratch/dane/reorg/precue_state"
KNOTS = np.array([5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50, 70, 100, 140, 200, 300], float)
LMAX, MAXEV, HORIZON = 300.0, 80, 600.0


def session_events(ses, subj):
    raw = pd.read_parquet(f"{DD}/{subj}/{ses}/df_trials.parquet").sort_values("trial").reset_index(drop=True)
    cue = raw.goCue_start_time_in_session.to_numpy(float)
    resp = (raw.animal_response < 2).to_numpy()
    rew = (raw.earned_reward.astype(float).fillna(0) + raw.extra_reward.astype(float).fillna(0)).to_numpy() > 0
    out_t = raw.reward_outcome_time_in_session.to_numpy(float)
    rt = raw.reward_time_in_session.to_numpy(float) if "reward_time_in_session" in raw else np.full(len(raw), np.nan)
    ev_t = np.where(resp, out_t, np.where(rew & np.isfinite(rt), rt, cue))
    ev_c = np.where(rew, 0, np.where(resp, 1, 2))
    return dict(trial=raw.trial.to_numpy(), cue=cue, ev_t=ev_t, ev_c=ev_c, outcome=np.where(resp, out_t, np.nan))


def event_mats(e, T):
    """Lags (s) and types of the up to 80 most recent earlier events before cue - 1 s, up to 600 s back."""
    n = len(e["cue"])
    Ls = np.full((n, MAXEV), np.nan)
    C = np.full((n, MAXEV), -1, int)
    for i in range(n):
        if not np.isfinite(T[i]):
            continue
        j = np.arange(i)[::-1][:MAXEV]
        lag = T[i] - e["ev_t"][j]
        ok = (e["ev_t"][j] < e["cue"][i] - 1.0) & (lag <= HORIZON) & np.isfinite(lag)
        k = ok.sum()
        Ls[i, :k], C[i, :k] = lag[ok], e["ev_c"][j][ok]
    return Ls, C


def tent(lag):
    lag = np.where(np.isfinite(lag), np.maximum(lag, KNOTS[0]), np.nan)
    W = np.zeros(lag.shape + (len(KNOTS),))
    for k in range(len(KNOTS)):
        w = np.zeros(lag.shape)
        if k > 0:
            m = (lag >= KNOTS[k - 1]) & (lag <= KNOTS[k])
            w[m] = (lag[m] - KNOTS[k - 1]) / (KNOTS[k] - KNOTS[k - 1])
        if k < len(KNOTS) - 1:
            m = (lag >= KNOTS[k]) & (lag < KNOTS[k + 1])
            w[m] = (KNOTS[k + 1] - lag[m]) / (KNOTS[k + 1] - KNOTS[k])
        if k == 0:
            w[lag == KNOTS[0]] = 1.0
        W[..., k] = np.nan_to_num(w)
    return W


def fir(Ls, C):
    W = tent(np.where(Ls <= LMAX, Ls, np.nan))
    return np.concatenate([(W * (C == c)[..., None]).sum(1) for c in range(3)], 1)


def demean(a, codes, ng):
    a = np.asarray(a, float).reshape(len(a), -1)
    cnt = np.bincount(codes, minlength=ng).astype(float)
    out = np.empty_like(a)
    for k in range(a.shape[1]):
        out[:, k] = a[:, k] - (np.bincount(codes, a[:, k], minlength=ng) / cnt)[codes]
    return out


def lsq(A, b):
    G = A.T @ A
    d = np.diag(G).copy()
    d[d <= 0] = 1e-12
    return np.linalg.solve(G + 1e-4 * np.diag(d) + 1e-12 * np.eye(len(d)), A.T @ b)


pr = pd.read_parquet(f"{PRE}/impulse_preds.parquet", columns=["subject", "session", "site", "trial", "region", "obs"])
pr = pr[pr.region == "latNAcc"]
pr["subject"] = pr.subject.astype(str)
print("impulse rows (DA):", len(pr), "sessions", pr.session.nunique(), "mice", pr.subject.nunique())
s5, Z, D, P, n_all = load()
s5 = s5[s5.region == "latNAcc"].reset_index(drop=True)
rng_split = np.random.default_rng(1)
NSPLIT = 3
res_rel, tails = [], []
for m, d in pr.groupby("subject"):
    d = d.sort_values(["session", "site", "trial"]).reset_index(drop=True)
    sessions = d.session.unique()
    ev = {s: session_events(s, m) for s in sessions}
    Xs, Xref = [], {}
    rows_X = np.zeros((len(d), 3 * len(KNOTS)))
    for s in sessions:
        e = ev[s]
        Ls, C = event_mats(e, e["cue"] - 0.5)
        Xf = fir(Ls, C)
        ix = np.where(d.session.to_numpy() == s)[0]
        pos = pd.Series(np.arange(len(e["trial"])), index=e["trial"]).reindex(d.trial.to_numpy()[ix]).to_numpy().astype(int)
        rows_X[ix] = Xf[pos]
    ss = (d.site + "|" + d.session).to_numpy()
    codes, uniq = pd.factorize(ss)
    ng = len(uniq)
    trial_dm = demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    y = d.obs.to_numpy(float)
    Xd = np.column_stack([demean(rows_X, codes, ng), trial_dm])
    rng = np.random.default_rng(0)
    fold_of = dict(zip(sessions, rng.permutation(len(sessions)) % 5))
    fold = d.session.map(fold_of).to_numpy()
    # held-out tails at outcome + 1 s for the s5 rows of this mouse
    g5 = s5[s5.subject == m]
    for f in range(5):
        tr_s = [s for s in sessions if fold_of[s] != f]
        te_s = [s for s in sessions if fold_of[s] == f and s in set(g5.ses_idx)]
        if not te_s:
            continue
        tr = np.isin(d.session.to_numpy(), tr_s)
        kfull = lsq(Xd[tr], y[tr])[:-1]
        halves = []
        for rep in range(NSPLIT):
            perm = rng_split.permutation(len(tr_s))
            hA = set(np.array(tr_s)[perm[: len(tr_s) // 2]])
            ia = np.isin(d.session.to_numpy(), list(hA))
            ib = tr & ~ia
            halves.append((lsq(Xd[ia], y[ia])[:-1], lsq(Xd[ib], y[ib])[:-1]))
        for s in te_s:
            e = ev[s]
            gg = g5[g5.ses_idx == s]
            Ls, C = event_mats(e, e["outcome"] + 1.0)
            Xf = fir(Ls, C)
            pos = pd.Series(np.arange(len(e["trial"])), index=e["trial"]).reindex(gg.trial.to_numpy()).to_numpy().astype(int)
            Xg = Xf[pos]
            t = pd.DataFrame(dict(subject=m, ses_idx=s, site=gg.site.to_numpy(), trial=gg.trial.to_numpy(), tail_stored=gg.tail_win.to_numpy(),
                                  tail_mine=Xg @ kfull))
            for r, (ka, kb) in enumerate(halves):
                t[f"A{r}"], t[f"B{r}"] = Xg @ ka, Xg @ kb
            tails.append(t)
T = pd.concat(tails, ignore_index=True)
print("held-out rows rebuilt:", len(T), "of", len(s5), "stage 4 s5_ok DA rows; mice", T.subject.nunique())
ok = T.tail_stored.notna() & T.tail_mine.notna()
print("replication of stored tail_win: r =", round(float(np.corrcoef(T.tail_stored[ok], T.tail_mine[ok])[0, 1]), 5),
      " max |diff| =", float(np.abs(T.tail_stored[ok] - T.tail_mine[ok]).max()))
# reliability
T["ss"] = T.site + "|" + T.ses_idx
rel = []
for m, g in T.groupby("subject"):
    for r in range(NSPLIT):
        a, b = g[f"A{r}"].to_numpy(), g[f"B{r}"].to_numpy()
        aw = a - g.groupby("ss")[f"A{r}"].transform("mean").to_numpy()
        bw = b - g.groupby("ss")[f"B{r}"].transform("mean").to_numpy()
        rr = np.corrcoef(a, b)[0, 1]
        rw = np.corrcoef(aw, bw)[0, 1]
        rel.append(dict(subject=m, rep=r, r_raw=rr, r_within=rw, sb_raw=2 * rr / (1 + rr), sb_within=2 * rw / (1 + rw),
                        sd_within=float(np.std(g.tail_stored - g.groupby("ss").tail_stored.transform("mean")))))
REL = pd.DataFrame(rel)
RM = REL.groupby("subject").mean(numeric_only=True)
print("split-half reliability per mouse (mean of 3 splits):\n", RM.round(3).to_string())
print("mean over mice: r_raw %.3f  r_within %.3f ; Spearman-Brown raw %.3f within %.3f" % tuple(RM[["r_raw", "r_within", "sb_raw", "sb_within"]].mean()))
RM.to_csv(OUT + "/c4a_reliability.csv")
T.to_pickle(OUT + "/c4a_tails.pkl")
