"""Check 3 (second part): in the 2 x 2, are the folds of the in-trial / between-trial sets interleaved? Guard effect on the
forward in-trial and between held-out R2 (own CV class, 6 sessions)."""
import sys
sys.path.insert(0, "/root/capsule/.claude/worktrees/agent-a319c68ec54405839/docs/dane_reorg")
from check_reverse_4_5 import *

if __name__ == "__main__":
    RECS = load_recs()
    rng = np.random.default_rng(777)
    ses = list(rng.choice(pairs.ses_idx.to_numpy(), 6, replace=False))
    rows = []
    for s in ses:
        rec = RECS[s]
        row = pairs[pairs.ses_idx == s].iloc[0]
        licks = em.filtered_licks(rec, SET)
        between, intrial, valid, t = my_sets(rec)
        Xa = raised_design(rec, licks)
        for name, rws in (("between", between), ("in_trial", intrial)):
            idx = np.flatnonzero(rws)
            parts = np.array_split(idx, 5)          # the builder's fold rule (MaskedFit.__init__)
            ranges = [(p[0], p[-1]) for p in parts]
            disjoint = all(ranges[i][1] < ranges[i + 1][0] for i in range(4))
            # trials cut by a fold boundary: a boundary falling inside a run of consecutive set samples
            cut = sum(1 for i in range(4) if parts[i][-1] + 1 == parts[i + 1][0])
            for lab, ch in (("DA", row["da"]), ("NE", row["ne"])):
                y = np.nan_to_num(rec["z"][ch])
                r0 = CV(Xa, y, rows=rws).r2(np.arange(Xa.shape[1]))
                r1 = CV(Xa, y, rows=rws, guard=100).r2(np.arange(Xa.shape[1]))
                rows.append(dict(session=s, set=name, signal=lab, folds_disjoint_in_time=disjoint, boundaries_inside_a_run=cut,
                                 r2=r0, r2_guard5s=r1, d=r1 - r0))
    df = pd.DataFrame(rows)
    print(df.round(4).to_string())
    print("max |d|", df.d.abs().max(), "mean d", df.d.mean())
    df.to_csv(f"{OUT}/check3b_forward_guard.csv", index=False)
