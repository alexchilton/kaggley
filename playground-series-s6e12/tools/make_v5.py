"""v5: section 6, a logistic-regression stack over the credited public OOF pool plus this notebook's own v3 stack.

    python tools/make_v5.py        (edits kernel/<slug>.ipynb in place; replaces section 6 if it is already there)

Measured before building (docs/queue.md, 2026-12-02): the 18 public members alone stack to CV 0.837371 (outer 5-fold seed 7);
our 25 arms on top read 0.837363; the CSV probe of that stack scored public LB 0.83866 vs v3's 0.83812.
The sources are mounted through kernel/kernel-metadata.json (dataset_sources, kernel_sources).
v10 (2026-12-12): + 91 members from 8 newer public banks, the set of scratch/stack_pub_v9.py 'v8 + all new' (CV 0.837568 with
our 25 arms; its CSV probe read public LB 0.83877). georgymamarin and asteriospanoras renamed their kernels; same output files.
v11 (S6-10): v10 mounted 107 of 111; the 4 members of the two renamed kernels were not found by slug. pub_file now falls back to the owner's name.
Then run tools/prep_push.py (section 5, no local paths, no outputs).
"""
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "kernel/s6e12-employee-attrition-eda-gbdt-blend.ipynb"
nb = json.loads(P.read_text())
src = lambda c: "".join(c["source"])
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cells = nb["cells"]
i6 = next((i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src(c).startswith("## 6.")), None)
if i6 is not None:                       # regenerate: drop the old section 6 (its markdown cell and the code cell after it)
    assert i6 + 2 == len(cells) and cells[i6 + 1]["cell_type"] == "code", "section 6 is not the last two cells"
    del cells[i6:]

SEC6_MD = """## 6. Stacking the public OOF pool

Our own members flatten near 0.8369 OOF (section 5).
Other authors have published out-of-fold (OOF) and test predictions on **the same folds** (StratifiedKFold(5, shuffle=True, random_state=42)).
An OOF file on the same folds can join our stack as one more member, with no leak: each row's prediction comes from a model that did not see that row.
Measured offline before this version: the public members alone stack to 0.837371 OOF; our 25 own arms on top add nothing (0.837363).
The public pool already covers our model families, so this section stacks the public members plus one member of ours: the section 4 stack.
v10 adds 91 members from eight newer public banks (marked v10 below). Offline, with our 25 arms in place of the section 4 stack, they lift the stack from 0.837394 to 0.837568; that stack, submitted as a file, scored public LB 0.83877 (v6: 0.83864).
This section run locally on the same files (111 members: 110 public + our section 4 stack) reads outer CV 0.837580; its test prediction has Spearman 0.99995 with that 0.83877 file.
Four members are blends whose weights were fitted on the full OOF labels (najiama's four, noir1112's logreg_stack, sirrajnish's blend, sanikamal's combined logit); their OOF score is optimistic by construction. Without the three new ones the offline stack reads 0.837558, so the gain does not come from them.

Each file is checked on our labels before it is used: it must have one row per train (test) row, no missing values, and an OOF AUC of at least 0.8.
A file in the wrong row order would read about 0.5 and is rejected.

| Author | Source | Members | Mechanism |
|---|---|---|---|
| najiama | [S6E12 OOF & Test Predictions](https://www.kaggle.com/datasets/najiama/s6e12-oof-and-test-predictions) (dataset) | 4 blends (04 added in v8) | nested blends of megayak's per-value TE + GLM-boosted shallow trees, his single LightGBM and yekenot's RealMLP; the files are rank-normalised, so we use the normal quantile of the rank |
| yekenot | [PS/S6/E12: RealMLP · PyTabKit](https://www.kaggle.com/code/yekenot/ps-s6-e12-realmlp-pytabkit) | 1 | RealMLP on rich inputs: every numeric column also as a category, monthly income in 400 quantile bins, inner-fold target encoding of 35 columns |
| monya1 | [Sparse Staircase GLM + Shallow GPU Stack](https://www.kaggle.com/code/monya1/s6e12-sparse-staircase-glm-shallow-gpu-stack) | 8 | an L2 logistic regression on one-hot value tokens (the staircase GLM); shallow XGBoost / LightGBM boosted from the GLM margin; XGBoost and CatBoost on target encodings; a token-embedding residual MLP |
| jinusun | [S6E12 CatBoost value-token OOF](https://www.kaggle.com/datasets/jinusun/s6e12-catboost-value-token-oof) (dataset) | 1 | CatBoost depth 6 that reads every numeric value as a categorical token, plus integer tokens and the leading 3-digit income chunk (max_ctr_complexity 2) |
| georgymamarin | [S6E12 \\| LB 0.83863: 16-model stack, OOF shared](https://www.kaggle.com/code/georgymamarin/s6e12-lb-0-83863-16-model-stack-oof-shared) | 1 | depth-2 boosted trees on per-value target encodings; most of the interaction gain sits in three column pairs (the kernel's oof.npy; renamed twice since v6, same file) |
| asteriospanoras | [S6E12 \\| EDA, OOF Bank, Best Public Score Explained](https://www.kaggle.com/code/asteriospanoras/s6e12-eda-oof-bank-best-public-score-explained) | 3 | a LightGBM, a target encoding of binned values, and a linear model |
| chovyxu | [Two-View GraphSAGE for Employee Attrition](https://www.kaggle.com/code/chovyxu/two-view-graphsage-for-employee-attrition) | 1 | a graph neural network: each row is a node linked to its nearest rows in two feature views, and GraphSAGE averages the neighbours' features |
| georgymamarin | [S6E12 OOF + Test Predictions: 55 Models, One Split](https://www.kaggle.com/datasets/georgymamarin/s6e12-oof-test-predictions-16-models-one-split) (dataset, v10) | 55 | 16 main + 39 lab members: GLM-start boosted trees, pair keys, value-TE trees, CatBoost, generative field-token transformers; his lab measures early-stopping and refit effects |
| ZhuRunda | [S6E12 Employee Attrition OOF Bank](https://www.kaggle.com/datasets/zhurunda/s6e12-attrition-oof-bank) (dataset, v10) | 7 | one-hot linear, a residual MLP, LightGBM / XGBoost / CatBoost at several depths |
| noir1112 | [S6E12 Attrition: OOF & Test Prediction Bank](https://www.kaggle.com/datasets/noir1112/s6e12-attrition-oof-and-test-prediction-bank) (dataset, v10) | 5 (1 blend) | LightGBM, CatBoost, 4-leaf LightGBM and depth-3 XGBoost on TE with a GLM start; logreg_stack is a stack fitted on full OOF labels |
| sirrajnish | [S6E12 LightGBM OOF and Test Predictions](https://www.kaggle.com/datasets/sirrajnish/s6e12-lightgbm-oof-and-test-predictions) (dataset, v10) | 3 (1 blend) | a deep and a shallow LightGBM, and their weighted blend |
| sanikamal | [S6E12 Employee Attrition OOF & Test Logits](https://www.kaggle.com/datasets/sanikamal/s6e12-employee-attrition-oof-and-test-logits) (dataset, v10) | 7 (1 blend) | screened GA2M, GLM-boosted XGBoost / LightGBM, all-exact CatBoost, loss-guided XGBoost, token PLR RealMLP, and his combined logit |
| dhananjayk2609 | [S6E12 Attrition: Own Members + Pool Manifest](https://www.kaggle.com/datasets/dhananjayk2609/s6e12-attrition-own-members) (dataset, v10) | 5 | XGBoost / LightGBM with original-data features, a raw LightGBM, a value GLM and a spline GLM |
| jinusun | [S6E12 generative field-token TF OOF](https://www.kaggle.com/datasets/jinusun/s6e12-generative-field-token-oof) (dataset, v10) | 8 | a small causal transformer learns P(fields \\| attrition) with a random field order per row; the score is the log-likelihood ratio of the two classes |
| lucifer19 | [Golden Signal S6E12 members](https://www.kaggle.com/datasets/lucifer19/golden-signal-s6e12-members) (dataset, v10) | 1 | own_dfm_s0, a DeepFM-style network |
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
def pub_file(slug, name, owner=None):
    # the input mount path differs between Kaggle images: take the shallowest file of that name under a path naming the source.
    # A renamed kernel mounts under a folder that is not its current slug: then match the owner's name in the path,
    # then a file name that only one source has.
    hits = sorted((p for p in _files if p.name == name and slug in str(p)), key=lambda p: len(p.parts))
    if not hits and owner: hits = sorted((p for p in _files if p.name == name and owner in p.parts), key=lambda p: len(p.parts))
    if not hits and owner: hits = sorted((p for p in _files if p.name == name and owner in str(p)), key=lambda p: len(p.parts))
    if not hits:
        hits = [p for p in _files if p.name == name]
        if len({p.parent for p in hits}) != 1: hits = []
    if not hits: raise FileNotFoundError(f'{name} of {slug}')
    return hits[0]
def as_logit(p):
    p = np.asarray(p, float)
    if p.min() < 0 or p.max() > 1: return p                      # already a raw score
    return _logit(np.clip(p, 1e-7, 1 - 1e-7))
def rank_z(p): return norm.ppf(rankdata(p) / (len(p) + 1))      # rank-normalised file -> normal quantile
def by_id(path, col, ids): return pd.read_csv(path).set_index('id')[col].reindex(ids).values

NJ, YK, MO = 's6e12-oof-and-test-predictions', 'ps-s6-e12-realmlp-pytabkit', 's6e12-sparse-staircase-glm-shallow-gpu-stack'
JS, GM = 's6e12-catboost-value-token-oof', 's6e12-lb-0-83863-16-model-stack-oof-shared'
AS, CX = 's6e12-eda-oof-bank-best-public-score-explained', 'two-view-graphsage-for-employee-attrition'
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
LOADERS['georgymamarin_pairs'] = lambda: (as_logit(np.load(pub_file(GM, 'oof.npy', 'georgymamarin'))), as_logit(np.load(pub_file(GM, 'test.npy', 'georgymamarin'))))
for n in ('lgb', 'tebin', 'linear'):
    LOADERS[f'asteriospanoras_{n}'] = lambda n=n: (as_logit(np.load(pub_file(AS, f'oof_{n}.npy', 'asteriospanoras'))), as_logit(np.load(pub_file(AS, f'test_{n}.npy', 'asteriospanoras'))))
for _o, _n in (('georgymamarin', 'oof.npy'), ('asteriospanoras', 'oof_lgb.npy')):   # where the two renamed kernels mounted
    try: print(f'{_o}: {pub_file(GM if _o == "georgymamarin" else AS, _n, _o).parent}')
    except FileNotFoundError: print(f'{_o}: {_n} NOT FOUND; input folders naming it:', sorted({str(p.parent) for p in _files if _o in str(p)})[:10])
LOADERS['chovyxu_graphsage'] = load_cx
LOADERS['ours_v3_stack'] = lambda: (as_logit(blend_oof), as_logit(blend_test))

# ---- v10: eight newer public banks. A bank that fails to load is one REJECTED row; its members are skipped. ----
rows = []
GD, ZR, NO = 's6e12-oof-test-predictions-16-models-one-split', 's6e12-attrition-oof-bank', 's6e12-attrition-oof-and-test-prediction-bank'
SR, SK, DH = 's6e12-lightgbm-oof-and-test-predictions', 's6e12-employee-attrition-oof-and-test-logits', 's6e12-attrition-own-members'
JG, LU = 's6e12-generative-field-token-oof', 'golden-signal-s6e12-members'
def pq_bank(slug, oof_name, test_name):
    o, t = pd.read_parquet(pub_file(slug, oof_name)), pd.read_parquet(pub_file(slug, test_name))
    if 'id' in o.columns: o = o.set_index('id').reindex(train[ID])      # rows by id when the file has one
    if 'id' in t.columns: t = t.set_index('id').reindex(test[ID])
    return {c: (o[c].values, t[c].values) for c in o.columns if c != 'fold' and c in t.columns}
def csv_bank(slug, oof_name, test_name, pairs):
    o = pd.read_csv(pub_file(slug, oof_name)).set_index('id').reindex(train[ID]); t = pd.read_csv(pub_file(slug, test_name)).set_index('id').reindex(test[ID])
    return {n: (o[a].values, t[b].values) for n, (a, b) in pairs.items()}
def npy_bank(slug, names, oof_fmt='{}_oof.npy', test_fmt='{}_test.npy'):
    return {n: (np.load(pub_file(slug, oof_fmt.format(n))), np.load(pub_file(slug, test_fmt.format(n)))) for n in names}
def noir():
    d = {}
    for c in ('lgbm', 'catboost', 'lgb4_te_glm', 'xgb3_te_glm', 'logreg_stack'):
        o = pd.read_csv(pub_file(NO, f'oof_{c}.csv')).set_index('id').pred.reindex(train[ID]); t = pd.read_csv(pub_file(NO, f'test_{c}.csv')).set_index('id').pred.reindex(test[ID])
        d[c] = (o.values, t.values)
    return d
def sanikamal():
    o = pd.read_csv(pub_file(SK, 'oof_predictions_v2.csv')); cs = [c for c in o.columns if c.startswith('logit_')]
    return csv_bank(SK, 'oof_predictions_v2.csv', 'test_logits_v2.csv', {**{c[6:]: (c, c) for c in cs}, 'combined': ('oof_logit', 'test_logit')})
def jinusun_gen():
    names = sorted({p.name[:-8] for p in _files if JG in str(p) and p.name.startswith('gen_tf') and p.name.endswith('_oof.npy')})
    return npy_bank(JG, [n for n in names if any(p.name == n + '_test.npy' and JG in str(p) for p in _files)])
BANKS = {
    'georgymamarin': lambda: pq_bank(GD, 'oof.parquet', 'test.parquet'),
    'georgymamarin_lab': lambda: pq_bank(GD, 'lab_oof.parquet', 'lab_test.parquet'),
    'zhurunda': lambda: pq_bank(ZR, 'oof_predictions.parquet', 'test_predictions.parquet'),
    'noir1112': noir,
    'sirrajnish': lambda: csv_bank(SR, 'oof_predictions.csv', 'test_predictions.csv', {'deep': ('oof_lgb_deep', 'pred_lgb_deep'),
                                   'shallow': ('oof_lgb_shallow', 'pred_lgb_shallow'), 'blend': ('oof_blend', 'pred_blend')}),
    'sanikamal': sanikamal,
    'dhananjayk2609': lambda: npy_bank(DH, ['xgb_orig', 'lgb_orig', 'lgb_raw', 'glm_value', 'glm_spline']),
    'jinusun': jinusun_gen,
    'lucifer19': lambda: npy_bank(LU, ['own_dfm_s0']),
}
BLENDS = {'najiama_blend_01', 'najiama_blend_02', 'najiama_blend_03', 'najiama_blend_04', 'noir1112_logreg_stack', 'sirrajnish_blend', 'sanikamal_combined'}
for bank, make in BANKS.items():
    try:
        d = make()
    except Exception as e:
        rows.append((bank + ' (bank)', np.nan, f'REJECTED: not found ({e})')); continue
    for c, (o, t) in d.items():
        LOADERS[f'{bank}_{c}'] = lambda o=o, t=t: (as_logit(o), as_logit(t))

pool = {}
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
check['blend (weights fitted on OOF labels)'] = [n in BLENDS for n in check.index]
pd.set_option('display.max_rows', 200)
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
print(f'{len(pnames)} members kept of {len(LOADERS)} loaders ({len(rows) - len(pnames)} rejected rows)')
print(f'public-pool stack OOF {METRIC} {PUB_CV:.6f} (outer CV, seed 7) | section 4 stack {BEST:.6f} | best single {check.iloc[:, 0].max():.6f}')
fig, ax = plt.subplots(figsize=(24, 4.5))
ax.bar(pnames, list(W6.values()), color=['#e08214' if w >= 0 else '#b2182b' for w in W6.values()]); ax.axhline(0, color='k', lw=0.5)
ax.set_title('public-pool stack weights (standardized logits)'); ax.tick_params(axis='x', rotation=90, labelsize=6)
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
if INTRO_NEW not in src(c0):
    assert INTRO_OLD in src(c0), "title cell changed: update INTRO_OLD"
    c0["source"] = src(c0).replace(INTRO_OLD, INTRO_NEW)
cells += [md(SEC6_MD), code(SEC6_CODE)]
P.write_text(json.dumps(nb, indent=1))
print("section 6 written:", len(cells), "cells")
