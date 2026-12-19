import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from train import load
def auc(t):
    r = t.z.rank(); n1 = int((t.teacher == 1).sum()); n0 = len(t) - n1
    return (r[t.teacher == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
C = load().set_index("id")
for name in ("base", "heavy"):
    d = pd.read_parquet(f"data/public/look74/score_{name}.parquet")
    for lk in ("heavy",):
        for w in ("held", "train0"):
            t = d[(d.look == lk) & (d.wording == w)].copy()
            t["teacher"] = C.loc[t.id, lk].values
            y, n = t[t.teacher == 1], t[t.teacher == 0]
            print(name, lk, w, "n yes", len(y), "no", len(n), "recall@P>=.5 %.3f" % (y.p >= .5).mean(), "false-yes %.3f" % (n.p >= .5).mean(),
                  "AUC vs teacher %.3f" % auc(t))
