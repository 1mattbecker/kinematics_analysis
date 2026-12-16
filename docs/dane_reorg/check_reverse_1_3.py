"""Checks 1 and 3: independent refit of the reverse model on 12 pair sessions; guard at fold edges."""
import sys, time
sys.path.insert(0, "/root/capsule/.claude/worktrees/agent-a319c68ec54405839/docs/dane_reorg")
from check_reverse_lib import *
import multiprocessing as mp

pairs = pd.read_csv(f"{OUT}/pairs.csv")
rs = pd.read_csv(f"{BUILD}/reverse_sessions.csv")
rs = rs[(rs.unit == "pair") & (rs.target == "ME")].set_index("session")
rng = np.random.default_rng(12345)
pick = []
for subj, g in pairs.groupby("subject_id"):
    pick.append(rng.choice(g.ses_idx.to_numpy()))
rest = [s for s in pairs.ses_idx if s not in pick]
pick += list(rng.choice(rest, 2, replace=False))
RECS = None
MODELS = {"base": ["E", "L"], "+DA": ["E", "L", "D"], "+NE": ["E", "L", "N"], "full": ["E", "L", "D", "N"],
          "DA alone": ["D"], "NE alone": ["N"], "E+L+N (for last)": ["E", "L", "N"]}


def job(ses):
    rec = RECS[ses]
    row = pairs[pairs.ses_idx == ses].iloc[0]
    licks = em.filtered_licks(rec, SET)
    X, g = session_design(rec, (row["da"], row["ne"]), licks)
    y = rec["me"].astype(float)
    out = dict(session=ses, subject=rec["subject"])
    for name, kw in (("", {}), ("g5", dict(guard=100)), ("g5t", dict(guard=100, test_trim=True))):
        cv = CV(X, y, **kw)
        r = {m: cv.r2(cols_of(g, t)) for m, t in MODELS.items()}
        out.update({f"{name}base": r["base"], f"{name}DA_add": r["+DA"] - r["base"], f"{name}NE_add": r["+NE"] - r["base"],
                    f"{name}full": r["full"], f"{name}DA_last": r["full"] - r["+NE"], f"{name}NE_last": r["full"] - r["+DA"],
                    f"{name}DA_alone": r["DA alone"], f"{name}NE_alone": r["NE alone"]})
    return out


if __name__ == "__main__":
    RECS = load_recs()
    t = time.time()
    with mp.get_context("fork").Pool(12) as p:
        res = p.map(job, pick, chunksize=1)
    df = pd.DataFrame(res)
    b = rs.loc[df.session]
    cmp = pd.DataFrame(dict(session=df.session.to_numpy(), subject=df.subject.to_numpy()))
    for mine, theirs in (("base", "R2cv: base E+L"), ("DA_add", "R2cv: DA added to E+L"), ("NE_add", "R2cv: NE added to E+L"),
                         ("full", "R2cv: full E+L+DA+NE"), ("DA_last", "R2cv: DA added last"), ("NE_last", "R2cv: NE added last"),
                         ("DA_alone", "R2cv: DA alone"), ("NE_alone", "R2cv: NE alone")):
        cmp[f"{mine}_mine"] = df[mine].to_numpy()
        cmp[f"{mine}_builder"] = b[theirs].to_numpy()
        cmp[f"{mine}_diff"] = cmp[f"{mine}_mine"] - cmp[f"{mine}_builder"]
        cmp[f"{mine}_guard5s"] = df[f"g5{mine}"].to_numpy()
        cmp[f"{mine}_guard5s_trim"] = df[f"g5t{mine}"].to_numpy()
    cmp.to_csv(f"{OUT}/check1_3.csv", index=False)
    pd.set_option("display.width", 250)
    print(cmp[["session"] + [c for c in cmp if c.endswith("_diff")]].round(4).to_string())
    print("max abs diff", cmp[[c for c in cmp if c.endswith("_diff")]].abs().max().round(4).to_dict())
    for m in ("base", "DA_add", "NE_add", "full", "DA_last", "NE_last"):
        print(m, "mine", cmp[f"{m}_mine"].mean().round(4), "guard", cmp[f"{m}_guard5s"].mean().round(4), "guard+trim",
              cmp[f"{m}_guard5s_trim"].mean().round(4), "max|guard-mine|", (cmp[f"{m}_guard5s"] - cmp[f"{m}_mine"]).abs().max().round(4))
    print("time", time.time() - t)
