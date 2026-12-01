"""Two arms on the same 5 folds (seed 42), OOF + test saved to out/arms/<name>_{oof,test}.npy.
A 'lgb_te_l3': every numeric column also as per-value target encoding (inner 5-fold OOF, smooth 20), LightGBM 3 leaves.
  Must win: OOF > our day-1 blend 0.836025 (public goodpjw2008 reports 0.836480 for this member).
B 'cat_allcat' (+ 'cat_allcat_s1' seed 1, 'cat_allcat_d6' depth 6; 2026-12-01: CatBoost carries the largest LR-stack weight, 0.36-0.38, so more CatBoost draws are the cheapest diversity): CatBoost with EVERY column as a categorical (its ordered target statistics = per-value TE with
  built-in combinations) plus the raw numerics. Our own idea, not in the public notebook. Must win: OOF > A."""
import os, sys, time, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
T0 = time.time(); arms = sys.argv[1:] or ["lgb_te_l3", "cat_allcat"]
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
y = (tr.attrition == "Yes").astype(int).values
CATS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
NUMS = [c for c in tr.columns if c not in CATS + ["id", "attrition"]]
for c in CATS:
    cat = pd.Categorical(pd.concat([tr[c], te[c]]).astype(str)).categories
    tr[c] = pd.Categorical(tr[c].astype(str), categories=cat); te[c] = pd.Categorical(te[c].astype(str), categories=cat)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y))
os.makedirs("out/arms", exist_ok=True)
def te_cols(Xa, ya, others, cols, smooth=20, seed=0):
    Xa = Xa.copy(); others = [o.copy() for o in others]; prior = ya.mean()
    for c in cols:
        ka = Xa[c].values; out = np.zeros(len(Xa))
        for i, j in StratifiedKFold(5, shuffle=True, random_state=seed).split(ka, ya):
            g = pd.DataFrame({"k": ka[i], "y": ya[i]}).groupby("k").y.agg(["sum", "count"])
            out[j] = pd.Series(ka[j]).map((g["sum"] + smooth * prior) / (g["count"] + smooth)).fillna(prior).values
        Xa["te_" + c] = out
        g = pd.DataFrame({"k": ka, "y": ya}).groupby("k").y.agg(["sum", "count"]); m = (g["sum"] + smooth * prior) / (g["count"] + smooth)
        for o in others: o["te_" + c] = pd.Series(o[c].values).map(m).fillna(prior).values
    return Xa, others
for arm in arms:
    oof, pred = np.zeros(len(tr)), np.zeros(len(te)); F = NUMS + CATS
    for k, (a, b) in enumerate(FOLDS):
        if arm == "lgb_te_l3":
            import lightgbm as lgb
            Xa, (Xb, Xt) = te_cols(tr[F].iloc[a], y[a], [tr[F].iloc[b], te[F]], NUMS, seed=k)
            P = dict(objective="binary", learning_rate=0.06, num_leaves=3, min_child_samples=100, subsample=0.8, subsample_freq=1,
                     colsample_bytree=0.5, reg_lambda=1.0, n_estimators=20000, verbose=-1, n_jobs=-1, random_state=0, max_cat_to_onehot=64, cat_smooth=10)
            m = lgb.LGBMClassifier(**P).fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
            it = m.best_iteration_
        else:
            from catboost import CatBoostClassifier
            def prep(X):
                X = X.copy()
                for c in NUMS: X["c_" + c] = X[c].astype(str)
                for c in CATS: X[c] = X[c].astype(str)
                return X
            Xa, Xb, Xt = prep(tr[F].iloc[a]), prep(tr[F].iloc[b]), prep(te[F])
            cf = CATS + ["c_" + c for c in NUMS]
            CB = {"cat_allcat": (4, 0), "cat_allcat_s1": (4, 1), "cat_allcat_d6": (6, 0), "cat_ctr2": (6, 0)}[arm]   # cat_ctr2: jindata's value-token CatBoost, pairs of values on   # (depth, seed): seed 1 = a second draw, depth 6 = a different shape
            m = CatBoostClassifier(iterations=6000, learning_rate=0.06, depth=CB[0], l2_leaf_reg=3, eval_metric="AUC", od_type="Iter", od_wait=300,
                                   random_seed=CB[1], verbose=0, thread_count=-1, max_ctr_complexity=2 if arm == "cat_ctr2" else 1)
            m.fit(Xa, y[a], cat_features=cf, eval_set=(Xb, y[b]), use_best_model=True); it = m.get_best_iteration()
        oof[b] = m.predict_proba(Xb)[:, 1]; pred += m.predict_proba(Xt)[:, 1] / 5
        print(f"{arm} fold {k}: auc {roc_auc_score(y[b], oof[b]):.6f} iters {it} {time.time()-T0:.0f}s", flush=True)
    np.save(f"out/arms/{arm}_oof.npy", oof); np.save(f"out/arms/{arm}_test.npy", pred)
    print(f"OOF {arm}: {roc_auc_score(y, oof):.6f}", flush=True)
print("ARM EXIT")
