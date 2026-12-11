"""v5: section 6, a logistic-regression stack over the credited public OOF pool plus this notebook's own v3 stack.

    python tools/make_v5.py        (edits kernel/<slug>.ipynb in place; run once on the v4 notebook)

Measured before building (docs/queue.md, 2026-12-02): the 18 public members alone stack to CV 0.837371 (outer 5-fold seed 7);
our 25 arms on top read 0.837363; the CSV probe of that stack scored public LB 0.83866 vs v3's 0.83812.
The sources are mounted through kernel/kernel-metadata.json (dataset_sources, kernel_sources).
Then run tools/prep_push.py (section 5, no local paths, no outputs).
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
if any(src(c).startswith("## 6.") for c in cells): sys.exit("v5 cells already present")

SEC6_MD = """## 6. Stacking the public OOF pool

Our own members flatten near 0.8369 OOF (section 5).
Other authors have published out-of-fold (OOF) and test predictions on **the same folds** (StratifiedKFold(5, shuffle=True, random_state=42)).
An OOF file on the same folds can join our stack as one more member, with no leak: each row's prediction comes from a model that did not see that row.
Measured offline before this version: the public members alone stack to 0.837371 OOF; our 25 own arms on top add nothing (0.837363).
The public pool already covers our model families, so this section stacks the public members plus one member of ours: the section 4 stack.

Each file is checked on our labels before it is used: it must have one row per train (test) row, no missing values, and an OOF AUC of at least 0.8.
A file in the wrong row order would read about 0.5 and is rejected.

| Author | Source | Members | Mechanism |
|---|---|---|---|
| najiama | [S6E12 OOF & Test Predictions](https://www.kaggle.com/datasets/najiama/s6e12-oof-and-test-predictions) (dataset) | 4 blends (04 added in v8) | nested blends of megayak's per-value TE + GLM-boosted shallow trees, his single LightGBM and yekenot's RealMLP; the files are rank-normalised, so we use the normal quantile of the rank |
| yekenot | [PS/S6/E12: RealMLP · PyTabKit](https://www.kaggle.com/code/yekenot/ps-s6-e12-realmlp-pytabkit) | 1 | RealMLP on rich inputs: every numeric column also as a category, monthly income in 400 quantile bins, inner-fold target encoding of 35 columns |
| monya1 | [Sparse Staircase GLM + Shallow GPU Stack](https://www.kaggle.com/code/monya1/s6e12-sparse-staircase-glm-shallow-gpu-stack) | 8 | an L2 logistic regression on one-hot value tokens (the staircase GLM); shallow XGBoost / LightGBM boosted from the GLM margin; XGBoost and CatBoost on target encodings; a token-embedding residual MLP |
| jinusun | [S6E12 CatBoost value-token OOF](https://www.kaggle.com/datasets/jinusun/s6e12-catboost-value-token-oof) (dataset) | 1 | CatBoost depth 6 that reads every numeric value as a categorical token, plus integer tokens and the leading 3-digit income chunk (max_ctr_complexity 2) |
| georgymamarin | [S6E12 - LB 0.83788: 3 pairs + per-value means](https://www.kaggle.com/code/georgymamarin/s6e12-lb-0-83788-3-pairs-per-value-means) | 1 | depth-2 boosted trees on per-value target encodings; most of the interaction gain sits in three column pairs |
| asteriospanoras | [S6E12 Starter: EDA + Baselines + OOF Bank](https://www.kaggle.com/code/asteriospanoras/s6e12-starter-eda-baselines-oof-bank) | 3 | a LightGBM, a target encoding of binned values, and a linear model |
| chovyxu | [Two-View GraphSAGE for Employee Attrition](https://www.kaggle.com/code/chovyxu/two-view-graphsage-for-employee-attrition) | 1 | a graph neural network: each row is a node linked to its nearest rows in two feature views, and GraphSAGE averages the neighbours' features |
| ours | section 4 of this notebook | 1 | the logistic-regression stack over our 13 members |

Some files hold raw scores (logits), not probabilities: a file with any value outside [0, 1] is used as it is; the others are turned into logits.
The stacker is the same as in section 4: a logistic regression on standardized logits, scored by an outer 5-fold split with seed 7, then fitted on all rows for the test prediction.
Thanks to every author above; please upvote their work if this stack helps you.
"""

SEC6_CODE = r"""
from scipy.stats import norm
from scipy.special import logit as _logit
PUB = Path('/kaggle/input') if KAGGLE else Path(os.environ.get('PG_PUB', 'pub'))
_files = [p for p in PUB.rglob('*') if p.is_file()]
def pub_file(slug, name):
    # the input mount path differs between Kaggle images: take the shallowest file of that name under a path naming the source
    hits = sorted((p for p in _files if p.name == name and slug in str(p)), key=lambda p: len(p.parts))
    if not hits: raise FileNotFoundError(f'{name} of {slug}')
    return hits[0]
def as_logit(p):
    p = np.asarray(p, float)
    if p.min() < 0 or p.max() > 1: return p                      # already a raw score
    return _logit(np.clip(p, 1e-7, 1 - 1e-7))
def rank_z(p): return norm.ppf(rankdata(p) / (len(p) + 1))      # rank-normalised file -> normal quantile
def by_id(path, col, ids): return pd.read_csv(path).set_index('id')[col].reindex(ids).values

NJ, YK, MO = 's6e12-oof-and-test-predictions', 'ps-s6-e12-realmlp-pytabkit', 's6e12-sparse-staircase-glm-shallow-gpu-stack'
JS, GM = 's6e12-catboost-value-token-oof', 's6e12-lb-0-83788-3-pairs-per-value-means'
AS, CX = 's6e12-starter-eda-baselines-oof-bank', 'two-view-graphsage-for-employee-attrition'
MONYA = ['cb_d6_te20', 'glm_staircase', 'lgb_pairte_glmboost', 'nn_token_resmlp', 'xgb_d2_multite_fe', 'xgb_d3_te20',
         'xgb_glmboost_d2', 'xgb_glmboost_d3']
def load_cx():
    z = np.load(pub_file(CX, 'v2_graphsage_fold_test_probabilities.npz'))
    t = pd.Series(z['probabilities'].mean(0), index=z['ids']).reindex(test[ID]).values
    return as_logit(by_id(pub_file(CX, 'v2_graphsage_oof.csv.gz'), 'graph_blend', train[ID])), as_logit(t)
LOADERS = {f'najiama_blend_{b}': (lambda b=b: (rank_z(by_id(pub_file(NJ, f'oof_blend_{b}.csv'), 'OOF_Pred', train[ID])),
                                               rank_z(by_id(pub_file(NJ, f'test_blend_{b}.csv'), TARGET, test[ID])))) for b in ('01', '02', '03', '04')}
LOADERS['yekenot_realmlp'] = lambda: (as_logit(by_id(pub_file(YK, 'oof_preds.csv'), TARGET, train[ID])),
                                      as_logit(by_id(pub_file(YK, 'submission.csv'), TARGET, test[ID])))
for n in MONYA:
    LOADERS[f'monya1_{n}'] = lambda n=n: (as_logit(np.load(pub_file(MO, f'{n}_oof.npy'))), as_logit(np.load(pub_file(MO, f'{n}_test.npy'))))
LOADERS['jinusun_cbtok_d6'] = lambda: (as_logit(np.load(pub_file(JS, 'cbtok_d6_oof.npy'))), as_logit(np.load(pub_file(JS, 'cbtok_d6_test.npy'))))
LOADERS['georgymamarin_pairs'] = lambda: (as_logit(np.load(pub_file(GM, 'oof.npy'))), as_logit(np.load(pub_file(GM, 'test.npy'))))
for n in ('lgb', 'tebin', 'linear'):
    LOADERS[f'asteriospanoras_{n}'] = lambda n=n: (as_logit(np.load(pub_file(AS, f'oof_{n}.npy'))), as_logit(np.load(pub_file(AS, f'test_{n}.npy'))))
LOADERS['chovyxu_graphsage'] = load_cx
LOADERS['ours_v3_stack'] = lambda: (as_logit(blend_oof), as_logit(blend_test))

pool, rows = {}, []
for n, load in LOADERS.items():
    try:
        o, t = load(); o, t = np.asarray(o, float).ravel(), np.asarray(t, float).ravel()
    except Exception as e:
        rows.append((n, np.nan, f'REJECTED: not found ({e})')); continue
    if len(o) != len(y) or len(t) != len(test): rows.append((n, np.nan, f'REJECTED: length {len(o)} / {len(t)}')); continue
    if not (np.isfinite(o).all() and np.isfinite(t).all()): rows.append((n, np.nan, 'REJECTED: NaN or inf')); continue
    a = score(y, o)
    if a < 0.8: rows.append((n, a, 'REJECTED: AUC < 0.8 (row order?)')); continue
    pool[n] = (o, t); rows.append((n, a, 'ok'))
check = pd.DataFrame(rows, columns=['member', f'OOF {METRIC} on our labels', 'status']).set_index('member')
display(check.round(6))
pnames = list(pool)
ZO = np.column_stack([pool[n][0] for n in pnames]); ZT = np.column_stack([pool[n][1] for n in pnames])
mu, sd = ZO.mean(0), ZO.std(0) + 1e-9; ZO, ZT = (ZO - mu) / sd, (ZT - mu) / sd
pub_oof = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(ZO, y):
    pub_oof[b] = LogisticRegression(C=1.0, max_iter=2000).fit(ZO[a], y[a]).decision_function(ZO[b])
PUB_CV = score(y, pub_oof)
stk6 = LogisticRegression(C=1.0, max_iter=2000).fit(ZO, y); pub_test = stk6.predict_proba(ZT)[:, 1]
W6 = dict(zip(pnames, [float(w) for w in stk6.coef_[0]]))
print(f'{len(pnames)} members kept of {len(LOADERS)}')
print(f'public-pool stack OOF {METRIC} {PUB_CV:.6f} (outer CV, seed 7) | section 4 stack {BEST:.6f} | best single {check.iloc[:, 0].max():.6f}')
fig, ax = plt.subplots(figsize=(14, 3.8))
ax.bar(pnames, list(W6.values()), color=['#e08214' if w >= 0 else '#b2182b' for w in W6.values()]); ax.axhline(0, color='k', lw=0.5)
ax.set_title('public-pool stack weights (standardized logits)'); ax.tick_params(axis='x', rotation=70)
plt.tight_layout(); plt.show()
sub = write_submission(pub_test)
sub.to_csv(OUT / 'submission.csv', index=False)
CV.update(public_pool_stack=round(float(PUB_CV), 6), public_pool_weights=W6)
(OUT / 'cv.json').write_text(json.dumps(CV, indent=2))
print(f'wrote {OUT / "submission.csv"} {sub.shape} from the public-pool stack'); display(sub.head())
"""

INTRO_OLD = "4. **A blend** chosen on the out-of-fold predictions, written in the sample_submission format.\n"
INTRO_NEW = INTRO_OLD + "6. **A stack of the public OOF pool**: credited out-of-fold predictions of other authors on the same folds, plus our own stack; this writes the final submission.\n"
c0 = cells[0]
assert INTRO_OLD in src(c0), "title cell changed: update INTRO_OLD"
c0["source"] = src(c0).replace(INTRO_OLD, INTRO_NEW)
cells += [md(SEC6_MD), code(SEC6_CODE)]
P.write_text(json.dumps(nb, indent=1))
print("v5 written:", len(cells), "cells")
