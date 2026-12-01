"""v2: insert section 3b (staircase + per-value TE LightGBM + all-categorical CatBoost) before '## 4. Blend' and replace
the 3-model grid blend with an N-model hill-climb on ranks. Input: the generated v1 notebook; output: same path."""
import json, sys
P = "kernel/s6e12-employee-attrition-eda-gbdt-blend.ipynb"
nb = json.load(open(P))
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
src = lambda c: "".join(c["source"])
NEW = [
md("""## 3b. The staircase: attrition jumps at every whole number

The 1-10 scores (burnout, engagement, manager support, work-life balance, perceived AI risk, last review) are written with one decimal.
If attrition rose smoothly with burnout, 4.9 and 5.0 would have almost the same rate.
They do not: the rate jumps at each integer and is flat inside it.
Credit: **goodpjw2008** found this ([S6E12 Part 1 | Staircase GAM Boost | LB 0.83830](https://www.kaggle.com/code/goodpjw2008/s6e12-part-1-staircase-gam-boost-lb-0-83830)); the plot below is our own check on the same data.
"""),
code(r'''
STEP_COLS = ['burnout_score', 'engagement_score', 'manager_support_score', 'work_life_balance_score']
fig, axs = plt.subplots(1, 4, figsize=(16, 3.2))
for ax, c in zip(axs, STEP_COLS):
    g = pd.DataFrame({'v': train[c].values, 'y': y}).groupby('v').y.agg(['mean', 'count'])
    g = g[g['count'] >= 200]
    ax.plot(g.index, 100 * g['mean'], '.', ms=3, color='#2166ac')
    for k in range(int(g.index.min()), int(g.index.max()) + 1): ax.axvline(k, color='#e08214', lw=0.5, alpha=0.6)
    ax.set_title(c); ax.set_xlabel('value (orange lines: integers)'); ax.set_ylabel('attrition %')
plt.tight_layout(); plt.show()
'''),
md("""### What this means for the models

- A tree that splits a raw number can find these steps, but it spends many splits on them.
- **Per-value target encoding** gives each exact value its own attrition rate, so every step is one feature.
  It is computed inside each training fold with an inner 5-fold split, so a row never sees its own label.
- With the steps already encoded, **very shallow trees** (3 leaves) only have to add interactions.
- Our own variant: **CatBoost with every column declared categorical**.
  CatBoost's ordered target statistics are a per-value encoding built into the library, and it also combines categories.
  This is not in the public notebooks; we measure it below.
"""),
code(r'''
import lightgbm as lgb
from catboost import CatBoostClassifier
NUMS = [c for c in X.columns if c not in CATS]

def add_te(Xa, ya, others, cols, smooth=20, seed=0):
    """Per-value target encoding: inner 5-fold OOF on the training part, full fit for validation and test."""
    Xa = Xa.copy(); others = [o.copy() for o in others]; prior = ya.mean()
    for c in cols:
        ka = Xa[c].values; o_ = np.zeros(len(Xa))
        for i, j in StratifiedKFold(5, shuffle=True, random_state=seed).split(ka, ya):
            g = pd.DataFrame({'k': ka[i], 'y': ya[i]}).groupby('k').y.agg(['sum', 'count'])
            o_[j] = pd.Series(ka[j]).map((g['sum'] + smooth * prior) / (g['count'] + smooth)).fillna(prior).values
        Xa['te_' + c] = o_
        g = pd.DataFrame({'k': ka, 'y': ya}).groupby('k').y.agg(['sum', 'count']); m = (g['sum'] + smooth * prior) / (g['count'] + smooth)
        for o in others: o['te_' + c] = pd.Series(o[c].values).map(m).fillna(prior).values
    return Xa, others

def run_custom(name, fold_fit):
    t0 = time.time(); o = np.zeros(len(X)); p = np.zeros(len(XT)); fold_scores[name] = []
    for k, (tr_i, va_i) in enumerate(FOLDS):
        ov, pt = fold_fit(k, tr_i, va_i); o[va_i] = ov; p += pt / len(FOLDS)
        fold_scores[name].append(score(y[va_i], ov)); print(f'  {name} fold {k}: {METRIC} {fold_scores[name][-1]:.5f}', flush=True)
    oof[name], pred[name], secs[name] = o, p, time.time() - t0
    np.save(OUT / f'oof_{name}.npy', o); np.save(OUT / f'test_{name}.npy', p)
    print(f'{name}: OOF {METRIC} {score(y, o):.5f}  ({secs[name] / 60:.1f} min)')

def fit_lgb_te(k, tr_i, va_i):
    Xa, (Xb, Xt) = add_te(X.iloc[tr_i], y[tr_i], [X.iloc[va_i], XT], NUMS, seed=k)
    m = lgb.LGBMClassifier(objective='binary', learning_rate=0.06, num_leaves=3, min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.5, reg_lambda=1.0, n_estimators=20000, verbose=-1, n_jobs=THREADS, random_state=0,
                           max_cat_to_onehot=64, cat_smooth=10)
    m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric='auc', callbacks=[lgb.early_stopping(300, verbose=False)])
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]
run_custom('LGB_TE_3leaves', fit_lgb_te)
'''),
code(r'''
def allcat(D):
    D = D.copy()
    for c in NUMS: D['c_' + c] = D[c].astype(str)
    for c in CATS: D[c] = D[c].astype(str)
    return D
XA, XTA = allcat(X), allcat(XT); CF = CATS + ['c_' + c for c in NUMS]
def fit_cat_allcat(k, tr_i, va_i):
    m = CatBoostClassifier(iterations=6000, learning_rate=0.06, depth=4, l2_leaf_reg=3, eval_metric='AUC', od_type='Iter', od_wait=300,
                           random_seed=0, verbose=0, thread_count=THREADS, max_ctr_complexity=1, train_dir=str(OUT / 'catboost_info'))
    m.fit(XA.iloc[tr_i], y[tr_i], cat_features=CF, eval_set=(XA.iloc[va_i], y[va_i]), use_best_model=True)
    return m.predict_proba(XA.iloc[va_i])[:, 1], m.predict_proba(XTA)[:, 1]
run_custom('Cat_AllCategorical', fit_cat_allcat)
names = list(oof)
display(pd.DataFrame({n: [score(y, oof[n]), secs[n] / 60] for n in names}, index=[f'OOF {METRIC}', 'minutes']).T.round(6))
'''),
]
BLEND_NEW = r'''
def norm(a): return rankdata(a) / len(a)
R = {n: norm(oof[n]) for n in names}; RT = {n: norm(pred[n]) for n in names}
# hill-climb: start from the best single model, add (with replacement) whichever model raises OOF AUC most, up to 40 steps
counts = {n: 0 for n in names}; best0 = max(names, key=lambda n: score(y, oof[n])); counts[best0] = 1
cur = R[best0].copy(); BEST = score(y, cur); hist = [BEST]
for step in range(40):
    tot = sum(counts.values()); cand = [(score(y, (cur * tot + R[n]) / (tot + 1)), n) for n in names]
    s, n = max(cand)
    if s <= BEST + 1e-7: break
    counts[n] += 1; cur = (cur * tot + R[n]) / (tot + 1); BEST = s; hist.append(s)
tot = sum(counts.values()); W = [counts[n] / tot for n in names]
EQUAL = score(y, sum(R[n] for n in names) / len(names))
print('weights', {n: round(w, 3) for n, w in zip(names, W)}, f'| blend OOF {METRIC} {BEST:.6f} | equal weights {EQUAL:.6f} | best single {max(score(y, oof[n]) for n in names):.6f}')
blend_oof = sum(w * R[n] for w, n in zip(W, names)); blend_test = sum(w * RT[n] for w, n in zip(W, names)); THR = 0.5
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
vals = [score(y, oof[n]) for n in names] + [EQUAL, BEST]
ax[0].bar(names + ['equal blend', 'chosen blend'], vals, color=['#2166ac'] * len(names) + ['#999', '#e08214'])
ax[0].set_ylim(min(vals) - 0.001, max(vals) + 0.0005); ax[0].set_title(f'OOF {METRIC}'); ax[0].tick_params(axis='x', rotation=25)
ax[1].bar(names, W, color='#e08214'); ax[1].set_ylim(0, 1); ax[1].set_title('blend weights'); ax[1].tick_params(axis='x', rotation=25)
plt.tight_layout(); plt.show()
'''
cells = nb["cells"]
i_blend = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src(c).startswith("## 4. Blend"))
if any(src(c).startswith("## 3b.") for c in cells): sys.exit("v2 cells already present")
cells[i_blend:i_blend] = NEW
i_blend = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src(c).startswith("## 4. Blend"))
cells[i_blend] = md("## 4. Blend\n\nAll five models are blended as ranks (AUC only sees order).\nThe weights come from a hill-climb on the OOF predictions: start from the best single model and keep adding whichever model raises OOF AUC most.\nThe blend's OOF score is slightly optimistic, because the weights were picked on the same rows.\n")
cells[i_blend + 1] = code(BLEND_NEW)
for c in cells:
    if c["cell_type"] == "markdown" and src(c).startswith("## 5. What next"):
        c["source"] = """## 5. What worked, what did not, what next

| Version | Change | OOF AUC | Public LB |
|---|---|---|---|
| v1 | LightGBM + XGBoost + CatBoost, default settings, grid blend | 0.836025 | 0.83727 |
| v2 | + per-value TE with 3-leaf LightGBM, + CatBoost with every column categorical, hill-climb blend | see section 4 | pending |

**Did not help (measured on the same folds):**
- Appending the original dataset (5,000 rows, uditjain13) to every training fold: LightGBM OOF 0.835278 vs 0.835234 without it (+0.00004, noise).

**Next:** income keyed by its leading 3-digit chunk; a GAM start margin for the trees (goodpjw2008); more seeds of the two new members.

Every number above was computed in this notebook unless credited.
If it helps you, an upvote is appreciated.
"""
json.dump(nb, open(P, "w"), indent=1)
print("v2 written:", len(cells), "cells")
