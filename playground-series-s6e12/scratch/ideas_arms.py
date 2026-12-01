"""Idea arms, all on the same 5 folds (seed 42) and the same base learner (per-value TE + LightGBM 3 leaves, OOF 0.836417).
Usage: ideas_arms.py <arm> [<arm> ...]; saves out/arms/<arm>_{oof,test}.npy and prints 'OOF <arm>: x'.
Arms and what must be true to win (OOF > 0.836417):
  orig_lr   : + a feature = logistic regression fitted on the 5k original rows only (forum: 0.816 AUC on train) - wins if it carries signal the TE misses.
  fe_well   : + wellbeing composite, burnout/engagement, overtime minus job-role mean, overtime x burnout (forum 763637) - wins if trees cannot build them.
  inc_chunk : + income keyed by its leading 3-digit chunk, target-encoded (goodpjw2008) - wins if the chunk key beats the raw value.
  leaves2 / leaves4 : 2 or 4 leaves - leaves sweep.
  gam_init  : per-value GAM (sparse logistic regression on one-hot of every value) as the trees' starting margin (goodpjw2008).
  seed1, seed2 : base with other bagging seeds (for the stack).
  flags     : + structural rule flags and gaps (monya1): total_working_years == age - 20 cap, years_since_promotion == / > years_at_company - wins if the trees miss exact-equality structure.
  glm       : NOT a tree arm: the sparse staircase GLM as its own stack member (monya1, ~0.8352): one-hot of exact values / 256-quantile bins,
              integer and first-decimal tokens of every float, income lead-3 chunk, rule flags; L2 logistic regression. Wins if it lifts the LR stack (different family).
  counts    : + log value count of every numeric column over train+test (megayak; lifted every tree in S6E11) - wins if rare values need less trust.
  glm2      : glm + pairwise crosses of the six 1-10 scores' integer parts - wins if score interactions carry signal the additive GLM misses."""
import os, sys, time, numpy as np, pandas as pd, lightgbm as lgb, scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
T0 = time.time()
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv"); og = pd.read_csv("data/orig/employee_attrition_hr_2026.csv")
y = (tr.attrition == "Yes").astype(int).values
CATS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
NUMS = [c for c in tr.columns if c not in CATS + ["id", "attrition"]]
for d in (tr, te, og):
    for c in CATS: d[c] = d[c].astype(str)
for c in CATS:
    cat = pd.Categorical(pd.concat([tr[c], te[c], og[c]])).categories
    for d in (tr, te, og): d[c] = pd.Categorical(d[c], categories=cat)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y))
P = dict(objective="binary", learning_rate=0.06, num_leaves=3, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
         reg_lambda=1.0, n_estimators=20000, verbose=-1, n_jobs=-1, random_state=0, max_cat_to_onehot=64, cat_smooth=10)
def add_te(Xa, ya, others, cols, smooth=20, seed=0):
    Xa = Xa.copy(); others = [o.copy() for o in others]; prior = ya.mean()
    for c in cols:
        ka = Xa[c].values; o_ = np.zeros(len(Xa))
        for i, j in StratifiedKFold(5, shuffle=True, random_state=seed).split(ka, ya):
            g = pd.DataFrame({"k": ka[i], "y": ya[i]}).groupby("k").y.agg(["sum", "count"])
            o_[j] = pd.Series(ka[j]).map((g["sum"] + smooth * prior) / (g["count"] + smooth)).fillna(prior).values
        Xa["te_" + c] = o_
        g = pd.DataFrame({"k": ka, "y": ya}).groupby("k").y.agg(["sum", "count"]); m = (g["sum"] + smooth * prior) / (g["count"] + smooth)
        for o in others: o["te_" + c] = pd.Series(o[c].values).map(m).fillna(prior).values
    return Xa, others
def extra(arm):
    """Row-wise / label-free extra columns for train and test (no target used)."""
    A, B = tr[NUMS + CATS].copy(), te[NUMS + CATS].copy(); te_cols = list(NUMS)
    if arm == "orig_lr":
        oh = OneHotEncoder(handle_unknown="ignore").fit(og[CATS].astype(str)); sc = StandardScaler().fit(og[NUMS])
        f = lambda d: sp.hstack([sp.csr_matrix(sc.transform(d[NUMS])), oh.transform(d[CATS].astype(str))]).tocsr()
        lr = LogisticRegression(C=1.0, max_iter=3000).fit(f(og), (og.attrition == "Yes").astype(int))
        A["orig_lr"], B["orig_lr"] = lr.decision_function(f(tr)), lr.decision_function(f(te))
        print("orig_lr alone AUC on train:", round(roc_auc_score(y, A["orig_lr"]), 5), flush=True)
    if arm == "fe_well":
        for D in (A, B):
            D["wellbeing"] = D.engagement_score + D.manager_support_score + D.work_life_balance_score - D.burnout_score
            D["burn_eng"] = D.burnout_score / (D.engagement_score + 0.1); D["ot_x_burn"] = D.overtime_hours_per_week * D.burnout_score
        role = pd.concat([A, B]).groupby("job_role", observed=True).overtime_hours_per_week.mean()
        for D in (A, B): D["ot_vs_role"] = D.overtime_hours_per_week - D.job_role.map(role).astype(float)
    if arm == "flags":
        for D in (A, B):
            cap = D.total_working_years - (D.age - 20)
            D["twy_cap_gap"] = cap; D["twy_on_cap"] = (cap.abs() < 0.05).astype(int)
            D["promo_gap"] = D.years_at_company - D.years_since_promotion
            D["ysp_eq_yac"] = (D.promo_gap.abs() < 0.05).astype(int); D["ysp_gt_yac"] = (D.promo_gap < -1e-6).astype(int)
    if arm == "counts":   # megayak / S6E11: how many train+test rows share each exact value (the generator's own frequency)
        both = pd.concat([A, B])
        for c in NUMS:
            vc = both[c].value_counts()
            for D in (A, B): D["cnt_" + c] = np.log1p(D[c].map(vc).astype(float))
    if arm == "inc_chunk":
        for D in (A, B):
            v = D.monthly_income.astype(int).values; D["inc_lead3"] = np.where(v >= 10000, v // 100 + 100000, v // 10)
        te_cols.append("inc_lead3")
    return A, B, te_cols
def gam_codes():
    allv = pd.concat([tr[NUMS + CATS], te[NUMS + CATS]], ignore_index=True); cols = []
    for c in NUMS + CATS:
        s = allv[c]
        if c in CATS: k = s.cat.codes.values
        else:
            u = np.sort(s.unique())
            k = np.searchsorted(u, s.values) if len(u) <= 256 else np.searchsorted(np.unique(np.quantile(s.values, np.linspace(0, 1, 257)[1:-1])), s.values, side="right")
        cols.append(k)
    K = np.stack(cols, 1); M = OneHotEncoder(handle_unknown="ignore").fit_transform(K).tocsr()
    return M[:len(tr)], M[len(tr):]
SCORES6 = ["burnout_score", "engagement_score", "manager_support_score", "work_life_balance_score", "perceived_ai_job_risk", "last_review_score"]
def glm_member(name="glm", pairs=False, C=0.05):
    allv = pd.concat([tr[NUMS + CATS], te[NUMS + CATS]], ignore_index=True); cols = []
    Mtr, Mte = gam_codes(); M0 = sp.vstack([Mtr, Mte])
    for c in NUMS:
        v = allv[c].values.astype(float)
        if not np.allclose(v, np.round(v)):
            cols += [np.floor(v + 1e-9).astype(int), np.round((v - np.floor(v + 1e-9)) * 10).astype(int)]
    inc = allv.monthly_income.astype(int).values; cols.append(np.where(inc >= 10000, inc // 100 + 100000, inc // 10))
    cap = allv.total_working_years - (allv.age - 20); gap = allv.years_at_company - allv.years_since_promotion
    cols += [(cap.abs() < 0.05).astype(int).values, (gap.abs() < 0.05).astype(int).values, (gap < -1e-6).astype(int).values]
    if pairs:   # glm2: every pair of the six 1-10 scores, crossed on their integer parts (15 pairs x ~100 cells)
        ip = {c: np.floor(allv[c].values.astype(float) + 1e-9).astype(int) for c in SCORES6}
        for i, c in enumerate(SCORES6):
            for d in SCORES6[i + 1:]: cols.append(ip[c] * 100 + ip[d])
    K = np.stack(cols, 1); M = sp.hstack([M0, OneHotEncoder(handle_unknown="ignore").fit_transform(K)]).tocsr()
    Mtr, Mte = M[:len(tr)], M[len(tr):]; print("glm design", M.shape, flush=True)
    oof, pred = np.zeros(len(tr)), np.zeros(len(te))
    for k, (a, b) in enumerate(FOLDS):
        g = LogisticRegression(C=C, max_iter=3000).fit(Mtr[a], y[a])
        oof[b] = g.decision_function(Mtr[b]); pred += g.decision_function(Mte) / 5
        print(f"{name} fold {k}: auc {roc_auc_score(y[b], oof[b]):.6f} {time.time()-T0:.0f}s", flush=True)
    np.save(f"out/arms/{name}_oof.npy", 1 / (1 + np.exp(-oof))); np.save(f"out/arms/{name}_test.npy", 1 / (1 + np.exp(-pred)))
    print(f"OOF {name}: {roc_auc_score(y, oof):.6f}", flush=True)
for arm in sys.argv[1:]:
    if arm == "glm":
        glm_member(); continue
    if arm == "glm2":
        glm_member("glm2", pairs=True); continue
    A, B, te_cols = extra(arm); params = dict(P)
    if arm == "leaves2": params["num_leaves"] = 2
    if arm == "leaves4": params.update(num_leaves=4, learning_rate=0.05)
    if arm.startswith("seed"): params.update(random_state=int(arm[4:]), bagging_seed=int(arm[4:]), feature_fraction_seed=int(arm[4:]))
    if arm == "gam_init": Mtr, Mte = gam_codes()
    oof, pred = np.zeros(len(tr)), np.zeros(len(te))
    for k, (a, b) in enumerate(FOLDS):
        Xa, (Xb, Xt) = add_te(A.iloc[a], y[a], [A.iloc[b], B], te_cols, seed=k)
        kw, ia, ib, it = {}, None, None, None
        if arm == "gam_init":
            g = LogisticRegression(C=0.05, max_iter=2000, solver="lbfgs").fit(Mtr[a], y[a])
            ia, ib, it = g.decision_function(Mtr[a]), g.decision_function(Mtr[b]), g.decision_function(Mte)
            print(f"  gam fold {k}: alone {roc_auc_score(y[b], ib):.6f}", flush=True)
            m = lgb.LGBMClassifier(**params).fit(Xa, y[a], init_score=ia, eval_set=[(Xb, y[b])], eval_init_score=[ib], eval_metric="auc",
                                                 callbacks=[lgb.early_stopping(300, verbose=False)])
            oof[b] = ib + m.predict(Xb, raw_score=True); pred += (it + m.predict(Xt, raw_score=True)) / 5
        else:
            m = lgb.LGBMClassifier(**params).fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
            oof[b] = m.predict_proba(Xb)[:, 1]; pred += m.predict_proba(Xt)[:, 1] / 5
        print(f"{arm} fold {k}: auc {roc_auc_score(y[b], oof[b]):.6f} iters {m.best_iteration_} {time.time()-T0:.0f}s", flush=True)
    np.save(f"out/arms/{arm}_oof.npy", oof); np.save(f"out/arms/{arm}_test.npy", pred)
    print(f"OOF {arm}: {roc_auc_score(y, oof):.6f}", flush=True)
print("IDEAS EXIT")
