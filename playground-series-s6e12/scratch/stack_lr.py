"""Stack test: does a logistic regression on the members' logits beat the rank blends? (forum: Deotte S6E9 stack on logits)

Members: every out/arms/<name>_oof.npy (same 5 folds, seed 42). Wins only if the members carry different errors
that a fitted linear weight (negative weights allowed) uses better than rank averaging.
The LR stack is scored by its own 5-fold CV over the OOF matrix (different split seed), so its score is out-of-sample.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

y = (pd.read_csv("data/train.csv")["attrition"].astype(str) == "Yes").astype(int).to_numpy()
names = sorted(os.path.basename(p)[:-8] for p in glob.glob("out/arms/*_oof.npy"))
O = {n: np.load(f"out/arms/{n}_oof.npy") for n in names}
for n in names:
    print(f"{n:12s} {roc_auc_score(y, O[n]):.6f}")
R = {n: rankdata(O[n]) / len(y) for n in names}
print("rank 50/50 lgb_te_l3 + cat_allcat", round(roc_auc_score(y, (R["lgb_te_l3"] + R["cat_allcat"]) / 2), 6))
print("rank equal, all", round(roc_auc_score(y, sum(R.values()) / len(names)), 6))

# hill-climb with replacement on ranks (in-sample weights, slightly optimistic)
cur = R[max(names, key=lambda n: roc_auc_score(y, R[n]))].copy(); k = 1; best = roc_auc_score(y, cur); cnt = {}
while True:
    s, n = max((roc_auc_score(y, (cur * k + R[n]) / (k + 1)), n) for n in names)
    if s <= best + 1e-7: break
    cur = (cur * k + R[n]) / (k + 1); k += 1; best = s; cnt[n] = cnt.get(n, 0) + 1
print("hill-climb all", round(best, 6), cnt)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


X = np.column_stack([logit(O[n]) for n in names])
for C in (0.01, 1.0):
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(X, y):
        m = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr]); oof[va] = m.predict_proba(X[va])[:, 1]
    full = LogisticRegression(C=C, max_iter=2000).fit(X, y)
    print(f"LR stack on logits C={C}: CV {roc_auc_score(y, oof):.6f}", dict(zip(names, full.coef_[0].round(3))))
print("STACK EXIT")
