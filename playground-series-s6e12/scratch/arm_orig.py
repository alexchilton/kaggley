"""Arm: append the 5,000-row original dataset to each training fold (never to validation). Must win: OOF AUC on the
competition train rows rises above the same LightGBM without it. Same folds, same params; one seed."""
import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
tr = pd.read_csv("data/train.csv"); o = pd.read_csv("data/orig/employee_attrition_hr_2026.csv").drop(columns="employee_id")
y = (tr.attrition == "Yes").astype(int).values; yo = (o.attrition == "Yes").astype(int).values
X = tr.drop(columns=["id", "attrition"]); Xo = o.drop(columns="attrition")[X.columns]
cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype == bool]
for c in cats:
    allv = pd.concat([X[c], Xo[c]]).astype(str).astype("category").cat.categories
    X[c] = pd.Categorical(X[c].astype(str), categories=allv); Xo[c] = pd.Categorical(Xo[c].astype(str), categories=allv)
print("train", X.shape, "pos", y.mean().round(4), "| orig", Xo.shape, "pos", yo.mean().round(4), flush=True)
P = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, n_estimators=3000)
oof = {"base": np.zeros(len(X)), "orig": np.zeros(len(X))}
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
    for arm in oof:
        Xa, ya = (pd.concat([X.iloc[a], Xo]), np.r_[y[a], yo]) if arm == "orig" else (X.iloc[a], y[a])
        m = lgb.LGBMClassifier(**P).fit(Xa, ya, eval_set=[(X.iloc[b], y[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[arm][b] = m.predict_proba(X.iloc[b])[:, 1]
        print(f"fold {k} {arm}: auc {roc_auc_score(y[b], oof[arm][b]):.6f} iters {m.best_iteration_}", flush=True)
for arm in oof: print(f"OOF {arm}: {roc_auc_score(y, oof[arm]):.6f}", flush=True)
print("ARM EXIT")
