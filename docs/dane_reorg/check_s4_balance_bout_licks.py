"""Stage 4 side check: the M-10 step 2 balance measure the equivalence skips.

``equiv_outcome_coding.py`` (section M-10) drops one balance measure that exists in one table only:
``bout_licks`` in the old table (``lick_matched_outcome_step2.BAL_MEASURES``) and ``licks_full_0_2`` in
the new one (``outcome_coding.BAL_MEASURES``), 120 rows each. Is that a rename (same values under two
names) or two different measures?

Same rows as ``section_m10`` (stage 4 default trial set, the four M-10 step 2 variants). Three
comparisons of the mouse-mean balance (before, after), keys variant x outcome x mouse:

1. old ``bout_licks`` vs new ``licks_full_0_2``      (the pair the equivalence drops)
2. old code on ``licks_full_0_2`` vs new ``licks_full_0_2``   (same measure, old vs new code)
3. old ``bout_licks`` vs new code on ``bout_licks``   (same measure, old vs new code)

Also the trial-level difference of the two columns. Writes
``docs/dane_reorg/check_s4_balance_bout_licks.csv``. Run from ``code/dane``::

    python ../../docs/dane_reorg/check_s4_balance_bout_licks.py
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import outcome_coding as oc                    # noqa: E402
from analysis import lick_matched_outcome_step2 as s2        # noqa: E402
from shared import matching as mt                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import equiv_outcome_coding as eq                            # noqa: E402

OUT = os.path.join(HERE, "check_s4_balance_bout_licks.csv")


def _diff(a, b):
    m = a.merge(b, on=["variant", "rewarded", "subject"], suffixes=("_a", "_b"))
    d = max(float(np.nanmax(np.abs(m[f"{c}_a"] - m[f"{c}_b"]))) for c in ("before", "after"))
    return len(a), len(b), len(m), d


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inp = oc.load_inputs(oc.Settings())
    t = inp["t"]
    rows = []
    x = t["bout_licks"] - t["licks_full_0_2"]
    rows.append(dict(what="trials: bout_licks - licks_full_0_2", n_a=len(t), n_b=len(t), n_both=len(t),
                     max_abs_diff=float(np.nanmax(np.abs(x))),
                     note=f"equal on {int((x == 0).sum())} of {int(x.notna().sum())} trials; "
                          f"mean bout_licks {t['bout_licks'].mean():.2f}, licks_full_0_2 {t['licks_full_0_2'].mean():.2f}, "
                          f"r = {t[['bout_licks', 'licks_full_0_2']].corr().iat[0, 1]:.3f}"))
    t_old = t.rename(columns={v: k for k, v in eq.C1_ME.items()}).rename(columns={"me_pre": "me_bl_precue"})
    strata = s2.variant_strata(t_old)
    old_b, old_f, new_b, new_f = [], [], [], []
    for k, v in eq.S2_VARIANT.items():
        tv = s2.match_on(t_old, strata[k])
        old_b.append(s2.balance(tv, ["bout_licks"]).assign(variant=v))
        old_f.append(s2.balance(tv, ["licks_full_0_2"]).assign(variant=v))
    s = oc.Settings()
    d = inp["d"].iloc[:0]          # balance does not read the long frame; no slopes needed
    mres = oc.matching(t, d, s, variants=list(eq.S2_VARIANT.values()), windows=["early_0_0.5"])
    # the new balance with bout_licks added, on the same matched trials (matching weights are per trial)
    bal = mres["balance"]
    newf = bal[bal["measure"] == "licks_full_0_2"]
    new_f = [mt.balance_summary(g.drop(columns="variant"))[0].assign(variant=v) for v, g in newf.groupby("variant")]
    # bout_licks with the new code: rerun the new matching with bout_licks among the balance measures
    saved = list(oc.BAL_MEASURES)
    try:
        oc.BAL_MEASURES[:] = saved + ["bout_licks"]
        b2 = oc.matching(t, d, s, variants=list(eq.S2_VARIANT.values()), windows=["early_0_0.5"])["balance"]
    finally:
        oc.BAL_MEASURES[:] = saved
    newb = b2[b2["measure"] == "bout_licks"]
    new_b = [mt.balance_summary(g.drop(columns="variant"))[0].assign(variant=v) for v, g in newb.groupby("variant")]
    cat = lambda z: pd.concat(z, ignore_index=True).assign(rewarded=lambda q: q["rewarded"].astype(bool))[
        ["variant", "rewarded", "subject", "before", "after"]]
    old_b, old_f, new_b, new_f = map(cat, (old_b, old_f, new_b, new_f))
    for what, a, b in (("old bout_licks vs new licks_full_0_2 (the pair the equivalence drops)", old_b, new_f),
                       ("old code licks_full_0_2 vs new licks_full_0_2 (same measure)", old_f, new_f),
                       ("old bout_licks vs new code bout_licks (same measure)", old_b, new_b)):
        na, nb, n, dmax = _diff(a, b)
        rows.append(dict(what=what, n_a=na, n_b=nb, n_both=n, max_abs_diff=dmax, note=""))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
