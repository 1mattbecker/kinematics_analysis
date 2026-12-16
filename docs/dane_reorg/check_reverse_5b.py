"""Check 5, the one-sample difference in 816214_2025-12-01."""
import sys
sys.path.insert(0, "/root/capsule/.claude/worktrees/agent-a319c68ec54405839/docs/dane_reorg")
from check_reverse_4_5 import *
RECS = load_recs()
rec = RECS["816214_2025-12-01"]
b, i, v, t = my_sets(rec)
fl, bs, sec = em.window_sets(rec, SPAN, SET)
d = np.flatnonzero(b != bs["between"])
print(d, t[d], (t[d] - rec["t0"]) * FS)
tr = rec["trials"]
cue = tr["goCue_start_time_in_session"].to_numpy(float)
out = tr["reward_outcome_time_in_session"].to_numpy(float)
for k in d:
    tt = t[k]
    for x, lab in [(x, "event") for x in np.r_[cue, out] if abs(x - tt) < 3.6]:
        print(lab, repr(x), "(event+3 - t)*fs =", (x + 3 - tt) * FS, "(next cue-0.5 - t)*fs=", (x - 0.5 - tt) * FS)
