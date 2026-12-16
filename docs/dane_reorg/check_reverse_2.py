"""Check 2: lag direction, synthetic signals through the builder's reverse_job path (and the forward ME block)."""
import sys, dataclasses
sys.path.insert(0, "/root/capsule/.claude/worktrees/agent-a319c68ec54405839/docs/dane_reorg")
from check_reverse_lib import *
from shared import task_model as tm

pairs = pd.read_csv(f"{OUT}/pairs.csv")
RECS = load_recs()
ses = "820691_2026-01-14"
row = pairs[pairs.ses_idx == ses].iloc[0]
rec0 = RECS[ses]
s = dataclasses.replace(SET, rev_n_shift=2, rev_window=False, rev_targets=("me",))
me = rec0["me"].astype(float)
z = lambda x: (x - x.mean()) / x.std()


def shift(x, k):
    """k > 0: delayed (signal follows ME by k samples): out[t] = x[t-k]; k < 0: advanced."""
    out = np.zeros_like(x)
    if k > 0:
        out[k:] = x[:-k]
    else:
        out[:k] = x[-k:]
    return out


def run_reverse(da_sig, ne_sig):
    rec = dict(rec0)
    rec["z"] = dict(rec0["z"])
    rec["z"][row["da"]] = da_sig
    rec["z"][row["ne"]] = ne_sig
    em._G.clear()
    em._G.update(settings=s, rrecs=[rec], rev_units={ses: [dict(unit="pair", D=row["da"], N=row["ne"], site="x|pair", region="DA+NE")]})
    r = em.reverse_job(0)["rows"][0]
    return {k: r[k] for k in ("R2cv: base E+L", "R2cv: DA alone", "R2cv: NE alone", "R2cv: DA added last", "R2cv: NE added last")}


rng = np.random.default_rng(0)
cases = {}
for k_s in (40, 10, -10, -40):          # +40 samples = 2 s delay
    cases[f"DA = ME delayed {k_s / 20:+.1f} s (positive: signal follows ME), NE = noise"] = (z(shift(me, k_s)), rng.standard_normal(len(me)))
# both in one run
cases["DA = ME delayed 2 s, NE = ME advanced 2 s"] = (z(shift(me, 40)), z(shift(me, -40)))
cases["DA = ME advanced 0.5 s (inside the 1 s lead), NE = ME advanced 2 s"] = (z(shift(me, -10)), z(shift(me, -40)))
cases["DA = ME delayed 5 s (outside +4 s), NE = ME advanced 1.5 s (outside 1 s)"] = (z(shift(me, 100)), z(shift(me, -30)))
res = []
for name, (d, n) in cases.items():
    r = run_reverse(d, n)
    res.append(dict(case=name, **{k.replace("R2cv: ", ""): round(v, 3) for k, v in r.items()}))
df = pd.DataFrame(res)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
print(df.to_string())
df.to_csv(f"{OUT}/check2_reverse.csv", index=False)

# forward ME block: signal(t) from ME lags -1..4 s (builder: tm.lagged_columns(me, fs, (-1, 4))), ridge CV on my class
y_me = me
M = tm.lagged_columns(z(me), 20.0, (-1.0, 4.0))
X = np.hstack([M, np.ones((len(me), 1))])
fw = []
for k_s in (40, 10, -10, -40):
    ysig = z(shift(me, k_s))
    cv = CV(X, ysig)
    fw.append(dict(case=f"signal = ME delayed {k_s / 20:+.1f} s", r2_forward_ME_lags_m1_to_p4=round(cv.r2(np.arange(X.shape[1])), 3)))
fw = pd.DataFrame(fw)
print(fw.to_string())
fw.to_csv(f"{OUT}/check2_forward.csv", index=False)
