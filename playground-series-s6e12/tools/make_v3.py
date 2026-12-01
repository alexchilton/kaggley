"""v3: eight more members (the measured arms) + a logistic-regression stack on logits instead of the rank hill-climb.

    python tools/make_v3.py        (edits kernel/<slug>.ipynb in place; run once on the v2 notebook)

Measured before building (docs/queue.md, 2026-12-01): LR stack over exactly these 13 members, outer 5-fold seed 7, CV 0.836842
vs the v2 hill-climb 0.836678. Then run tools/prep_push.py (section 5, no local paths, no outputs).
"""
import json
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "kernel/s6e12-employee-attrition-eda-gbdt-blend.ipynb"
nb = json.loads(P.read_text())
src = lambda c: "".join(c["source"])
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cells = nb["cells"]
if any(src(c).startswith("## 3c.") for c in cells): sys.exit("v3 cells already present")

SEC3C_MD = """## 3c. Eight more members for a stack

Section 5 lists ideas that did not beat the 3-leaf model on their own.
Several of them still help a **stack**, because they make slightly different mistakes.
Each member below is the 3-leaf target-encoded LightGBM with one change, plus one model from a different family:

| Member | Change | What it adds |
|---|---|---|
| LGB_TE_seed1, LGB_TE_seed2 | other bagging seeds | averages out seed noise (about +-0.0001 AUC) |
| LGB_TE_4leaves, LGB_TE_2leaves | 4 or 2 leaves | 2 leaves is worse alone but gets a negative stack weight: it is the "no interactions" contrast |
| LGB_TE_wellbeing | wellbeing composite, burnout / engagement, overtime vs job-role mean (forum) | rows where the ratios matter |
| LGB_TE_income3 | income keyed by its leading 3 digits (goodpjw2008) | the income staircase |
| LGB_TE_flags | total_working_years == age - 20, years_since_promotion == / > years_at_company (monya1) | exact-equality structure |
| GLM | logistic regression on one-hot tokens: every exact value, integer and first decimal, income chunk, flags | a different model family: no trees at all |

The GLM idea is **monya1**'s ([Sparse Staircase GLM + Shallow GPU Stack](https://www.kaggle.com/code/monya1/s6e12-sparse-staircase-glm-shallow-gpu-stack)).
We had tried the same GLM as the trees' starting margin and lost 0.0005; as its own member it is the largest stack weight.
"""

SEC3C_CODE = r"""
import scipy.sparse as sps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

def extra_cols(D, kind):
    D = D.copy(); te_cols = list(NUMS)
    if kind == 'wellbeing':
        D['wellbeing'] = D.engagement_score + D.manager_support_score + D.work_life_balance_score - D.burnout_score
        D['burn_eng'] = D.burnout_score / (D.engagement_score + 0.1); D['ot_x_burn'] = D.overtime_hours_per_week * D.burnout_score
        role = pd.concat([X, XT]).groupby('job_role', observed=True).overtime_hours_per_week.mean()
        D['ot_vs_role'] = D.overtime_hours_per_week - D.job_role.map(role).astype(float)
    if kind == 'income3':
        v = D.monthly_income.astype(int).values; D['inc_lead3'] = np.where(v >= 10000, v // 100 + 100000, v // 10); te_cols.append('inc_lead3')
    if kind == 'flags':
        cap = D.total_working_years - (D.age - 20); D['twy_cap_gap'] = cap; D['twy_on_cap'] = (cap.abs() < 0.05).astype(int)
        D['promo_gap'] = D.years_at_company - D.years_since_promotion
        D['ysp_eq_yac'] = (D.promo_gap.abs() < 0.05).astype(int); D['ysp_gt_yac'] = (D.promo_gap < -1e-6).astype(int)
    return D, te_cols

def lgb_te_variant(kind='', seed=0, leaves=3, lr=0.06):
    XV, te_cols = extra_cols(X, kind); XTV, _ = extra_cols(XT, kind)
    def fit(k, tr_i, va_i):
        Xa, (Xb, Xt) = add_te(XV.iloc[tr_i], y[tr_i], [XV.iloc[va_i], XTV], te_cols, seed=k)
        m = lgb.LGBMClassifier(objective='binary', learning_rate=lr, num_leaves=leaves, min_child_samples=100, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, reg_lambda=1.0, n_estimators=20000, verbose=-1, n_jobs=THREADS, random_state=seed,
                               bagging_seed=seed, feature_fraction_seed=seed, max_cat_to_onehot=64, cat_smooth=10)
        m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric='auc', callbacks=[lgb.early_stopping(300, verbose=False)])
        return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]
    return fit

run_custom('LGB_TE_seed1', lgb_te_variant(seed=1))
run_custom('LGB_TE_seed2', lgb_te_variant(seed=2))
run_custom('LGB_TE_4leaves', lgb_te_variant(leaves=4, lr=0.05))
run_custom('LGB_TE_2leaves', lgb_te_variant(leaves=2))
run_custom('LGB_TE_wellbeing', lgb_te_variant('wellbeing'))
run_custom('LGB_TE_income3', lgb_te_variant('income3'))
run_custom('LGB_TE_flags', lgb_te_variant('flags'))

# GLM: one-hot tokens -> L2 logistic regression
allv = pd.concat([X, XT], ignore_index=True); toks = []
for c in CATS: toks.append(pd.factorize(allv[c].astype(str))[0])
for c in NUMS:
    v = allv[c].values.astype(float); u = np.unique(v)
    toks.append(np.searchsorted(u, v) if len(u) <= 256 else np.searchsorted(np.unique(np.quantile(v, np.linspace(0, 1, 257)[1:-1])), v, side='right'))
    if not np.allclose(v, np.round(v)):
        ip = np.floor(v + 1e-9); toks += [pd.factorize(ip)[0], np.round((v - ip) * 10).astype(int)]
inc = allv.monthly_income.astype(int).values; toks.append(np.where(inc >= 10000, inc // 100 + 100000, inc // 10))
cap = allv.total_working_years - (allv.age - 20); gap = allv.years_at_company - allv.years_since_promotion
toks += [(cap.abs() < 0.05).astype(int).values, (gap.abs() < 0.05).astype(int).values, (gap < -1e-6).astype(int).values]
M = OneHotEncoder(handle_unknown='ignore').fit_transform(np.stack(toks, 1)).tocsr(); Mtr, Mte = M[:len(X)], M[len(X):]
print('GLM design', M.shape)
def fit_glm(k, tr_i, va_i):
    g = LogisticRegression(C=0.05, max_iter=3000).fit(Mtr[tr_i], y[tr_i])
    return g.predict_proba(Mtr[va_i])[:, 1], g.predict_proba(Mte)[:, 1]
run_custom('GLM', fit_glm)
names = list(oof)
display(pd.DataFrame({n: [score(y, oof[n]), secs[n] / 60] for n in names}, index=[f'OOF {METRIC}', 'minutes']).T.round(6))
"""

BLEND_MD = """## 4. Stack

All members are combined by a logistic regression on their standardized logits (forum: Chris Deotte's S6E9 stack on logits; monya1 does the same).
Unlike the rank hill-climb of v2, weights can be negative, so a weaker member can still correct a stronger one.
The stack's own score comes from an outer 5-fold split with a different seed (7): no row is scored by a stacker that saw its label.
The test prediction uses the stacker fitted on all rows.
"""

BLEND_CODE = r"""
from scipy.special import logit as _logit
def to_logit(p): return _logit(np.clip(p, 1e-7, 1 - 1e-7))
ZO = np.column_stack([to_logit(oof[n]) for n in names]); ZT = np.column_stack([to_logit(pred[n]) for n in names])
mu, sd = ZO.mean(0), ZO.std(0) + 1e-9; ZO, ZT = (ZO - mu) / sd, (ZT - mu) / sd
blend_oof = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(ZO, y):
    blend_oof[b] = LogisticRegression(C=1.0, max_iter=2000).fit(ZO[a], y[a]).predict_proba(ZO[b])[:, 1]
BEST = score(y, blend_oof)
stk = LogisticRegression(C=1.0, max_iter=2000).fit(ZO, y); blend_test = stk.predict_proba(ZT)[:, 1]; THR = 0.5
W = [float(w) for w in stk.coef_[0]]
EQUAL = score(y, sum(rankdata(oof[n]) for n in names))
print(f'stack OOF {METRIC} {BEST:.6f} (outer CV) | equal rank average {EQUAL:.6f} | best single {max(score(y, oof[n]) for n in names):.6f}')
fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
vals = [score(y, oof[n]) for n in names] + [EQUAL, BEST]
ax[0].bar(names + ['equal ranks', 'LR stack'], vals, color=['#2166ac'] * len(names) + ['#999', '#e08214'])
ax[0].set_ylim(min(vals) - 0.001, max(vals) + 0.0005); ax[0].set_title(f'OOF {METRIC}'); ax[0].tick_params(axis='x', rotation=60)
ax[1].bar(names, W, color=['#e08214' if w >= 0 else '#b2182b' for w in W]); ax[1].axhline(0, color='k', lw=0.5)
ax[1].set_title('stack weights (standardized logits)'); ax[1].tick_params(axis='x', rotation=60)
plt.tight_layout(); plt.show()
"""

i4 = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src(c).startswith("## 4. Blend"))
cells[i4:i4] = [md(SEC3C_MD), code(SEC3C_CODE)]
i4 = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src(c).startswith("## 4. Blend"))
cells[i4] = md(BLEND_MD); cells[i4 + 1] = code(BLEND_CODE)
P.write_text(json.dumps(nb, indent=1))
print("v3 written:", len(cells), "cells")
