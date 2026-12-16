"""Summarise checks 6 and 7 (session -> mouse means, Wilcoxon over mice)."""
import numpy as np
import pandas as pd
from scipy import stats

OUT = "/root/capsule/scratch/dane/r_check_reverse"
BUILD = "/root/capsule/scratch/dane/r_reverse_model/encoding_model"
df = pd.read_csv(f"{OUT}/check6_7_sessions.csv")
pd.set_option("display.width", 220)


def mouse_mean(col):
    m = df.groupby("subject")[col].mean()
    p = stats.wilcoxon(m).pvalue if len(m) > 5 and (m != 0).any() else np.nan
    return m.mean(), m.std(ddof=1) / np.sqrt(len(m)), int((m > 0).sum()), len(m), p


print("== (i) reliability proxies (session mean over 106; mouse spread in brackets)")
for c in ("lag1_ac", "frac_var_1_3Hz", "rough"):
    for s in ("DA", "NE"):
        m = df.groupby("subject")[f"{s}_{c}"].mean()
        print(f"{s} {c}: {m.mean():.4f} [{m.min():.4f}, {m.max():.4f}]")
print()
print("== configurations: mouse mean +- sem (mice>0 of n; p)")
rows = []
for cfg in ("all", "between", "lickfree", "between_lickfree", "resid"):
    r = dict(config=cfg)
    for k in ("base", "DA_add", "NE_add", "DA_last", "NE_last", "full"):
        col = f"{cfg}__{k}"
        mm, sem, npos, n, p = mouse_mean(col)
        r[k] = f"{mm:.4f}+-{sem:.4f} ({npos}/{n})"
    if f"{cfg}__n" in df:
        r["samples_per_session_mean"] = int(df[f"{cfg}__n"].mean())
        r["min_samples"] = int(df[f"{cfg}__n"].min())
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
print("residualised signals: share of variance left after E+L: DA %.3f NE %.3f" % (df.resid_frac_D.mean(), df.resid_frac_N.mean()))
print()
print("== sessions with NE_last > DA_last by config:")
for cfg in ("all", "between", "lickfree", "between_lickfree", "resid"):
    print(cfg, int((df[f"{cfg}__NE_last"] > df[f"{cfg}__DA_last"]).sum()), "/", len(df),
          " ratio of mouse means NE/DA:", round(df.groupby("subject")[f"{cfg}__NE_last"].mean().mean() / df.groupby("subject")[f"{cfg}__DA_last"].mean().mean(), 1))
print()
print("== NE degraded with low-passed noise (noise power = ratio x NE power; reliability ~ 1/(1+ratio))")
for r in (1.0, 4.0, 9.0):
    mm, sem, npos, n, p = mouse_mean(f"NEdeg{r}__NE_last")
    mm2, *_ = mouse_mean(f"NEdeg{r}__NE_alone")
    print(f"ratio {r}: reliability {1 / (1 + r):.2f}  NE added last {mm:.4f}+-{sem:.4f}  NE alone {mm2:.3f}")
print("undegraded NE_last", mouse_mean("all__NE_last")[:2], " DA_last", mouse_mean("all__DA_last")[:2])
print()
print("== check 7: my shift null (10 shifts/session, own seeds, tested signal only, >= 60 s)")
for s in ("DA", "NE"):
    for what in ("last_obs", "last_null_med", "last_null_max", "add_null_med"):
        mm, sem, npos, n, p = mouse_mean(f"{s}_{what}")
        print(f"{s} {what}: {mm:.4f}+-{sem:.4f}")
    obs = df[f"{s}_last_obs"]; mx = df[f"{s}_last_null_max"]
    print(f"{s}: sessions with observed above all 10 of my shifts: {int((obs > mx).sum())}/{len(df)}")
b = pd.read_csv(f"{BUILD}/reverse_sessions.csv")
b = b[(b.unit == "pair") & (b.target == "ME")].set_index("session")
for s in ("DA", "NE"):
    mine = df.set_index("session")[f"{s}_last_null_med"]
    theirs = b[f"{s} added last null"]
    print(f"{s} null median: mine mean {mine.mean():.4f}, builder mean {theirs.loc[mine.index].mean():.4f}; "
          f"corr over sessions {np.corrcoef(mine, theirs.loc[mine.index])[0, 1]:.2f}; builder max {theirs.max():.4f} min {theirs.min():.4f}")
    o = df.set_index("session")[f"{s}_last_obs"]
    print(f"{s} observed added last: mine vs builder max abs diff {np.abs(o - b[f'R2cv: {s} added last'].loc[o.index]).max():.5f}")
