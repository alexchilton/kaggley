"""Build the day-1 notebook for any Playground Series episode: section 0, the metric by counterexample, a detailed EDA,
LightGBM / XGBoost / CatBoost with 5-fold CV, a blend chosen on OOF, and submission.csv in the sample_submission format.

    python make_nb.py <data_dir> --slug playground-series-s6e12 --out <kernel_dir> [--pages pages.csv] [--no-search]

Generic version of playground-s6e11/tools/make_nb.py at adfde38 (the day-1 notebook, v2: find train.csv with rglob).
Target, id column, task type and submission format come from train.csv vs test.csv vs sample_submission.csv (detect.py).
The metric comes from the evaluation page (`kaggle competitions pages list`); when no rule matches, it is picked by task type
and the notebook prints that it is an assumption.
The notebook runs on Kaggle (/kaggle/input, CPU) and locally (PG_DATA / PG_OUT environment variables, else the baked paths).
"""
import argparse
import json
import re
from pathlib import Path

import nbformat as nbf

import detect

HERE = Path(__file__).resolve().parent
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

METRIC_NAMES = {
    "auc": "ROC AUC", "logloss": "log loss", "rmse": "RMSE", "rmsle": "RMSLE", "mae": "MAE", "mape": "MAPE", "r2": "R2",
    "accuracy": "accuracy", "balanced_accuracy": "balanced accuracy", "f1": "F1", "f1_macro": "macro F1", "mcc": "MCC",
    "map@k": "MAP@{k}", "qwk": "quadratic weighted kappa",
}


def episode(slug):
    m = re.search(r"s(\d+)e(\d+)", slug)
    return f"S{m.group(1)}E{m.group(2)}" if m else ""


def short_goal(goal, fallback):
    g = re.sub(r"[^\w\s-]", " ", goal or "").strip()
    g = re.sub(r"^(predicting|predict|classifying|forecasting|estimating)\s+(the\s+)?", "", g, flags=re.I)
    words = g.split()
    return " ".join(w[:1].upper() + w[1:] for w in words) if words else fallback


def make_title(slug, goal, target):
    ep = episode(slug)
    words = short_goal(goal, target.replace("_", " ").title()).split()
    while words:
        t = f"{ep} {' '.join(words)}: EDA + GBDT Blend".strip()
        if len(t) <= 50:
            return t
        words = words[:-1]
    return f"{ep or 'Playground'}: EDA + GBDT Blend"


def kernel_slug(title):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", title.lower())).strip("-")


# ------------------------------------------------------------------------------------------------------------------
# Notebook cells. CFG is injected into the setup cell; everything else is the same text for every episode.

SETUP = r'''
import os, time, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn import metrics as skm
from scipy.stats import rankdata, ks_2samp, spearmanr
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', font_scale=0.9)
T0 = time.time()

CFG = json.loads(__CFG__)
SLUG, TARGET, ID, TASK, METRIC = CFG['slug'], CFG['target'], CFG['id_col'], CFG['task'], CFG['metric']
SUB_FORMAT, TOPK, POS = CFG['sub_format'], CFG['topk'], CFG['pos_label']

# run-length knobs (CPU budget), all in one place
N_FOLDS, SEED = 5, 42
LR, MAX_ROUNDS, EARLY_STOP = 0.05, 5000, 100       # LightGBM / XGBoost
CAT_LR, CAT_ITERS = 0.08, 3000                     # CatBoost
EDA_ROWS, ADV_ROWS, MAX_FEATURE_PLOTS = 200_000, 200_000, 80

KAGGLE = Path('/kaggle/input').exists()
def find_data(root):
    # the competition mount path differs between Kaggle images: take the shallowest folder that has all three files
    for tr in sorted(Path(root).rglob('train.csv'), key=lambda p: len(p.parts)):
        if (tr.parent / 'test.csv').exists() and list(tr.parent.glob('sample_submission*.csv')):
            return tr.parent
    raise FileNotFoundError(f'no train.csv + test.csv + sample_submission*.csv under {root}')
DATA = find_data('/kaggle/input' if KAGGLE else os.environ.get('PG_DATA', CFG['local_data']))
OUT = Path('/kaggle/working') if KAGGLE else Path(os.environ.get('PG_OUT', 'out'))
OUT.mkdir(parents=True, exist_ok=True)
THREADS = os.cpu_count()
train = pd.read_csv(DATA / 'train.csv'); test = pd.read_csv(DATA / 'test.csv')
sample = pd.read_csv(sorted(DATA.glob('sample_submission*.csv'))[0])
print(f'{SLUG}: train {train.shape}, test {test.shape}, sample {sample.shape}, data {DATA}, cores {THREADS}')
print(f'target {TARGET!r}, id {ID!r}, task {TASK}, submission format {SUB_FORMAT}' + (f' (top {TOPK})' if TOPK else ''))
print(f'metric {METRIC}: {CFG["metric_source"]}')
for n in CFG['notes']: print('note:', n)
'''

ENCODE = r'''
# ---- the target, encoded once -------------------------------------------------------------------------------------
HIGHER = METRIC not in ('logloss', 'rmse', 'rmsle', 'mae', 'mape')
if TASK == 'binary':
    LABELS = sorted(train[TARGET].dropna().unique().tolist(), key=str)
    NEG = [l for l in LABELS if l != POS][0]
    y = (train[TARGET] == POS).astype(int).values
    CLASSES = [NEG, POS]
elif TASK == 'multiclass':
    CLASSES = sorted(train[TARGET].dropna().unique().tolist(), key=str)
    y = pd.Categorical(train[TARGET], categories=CLASSES).codes.astype(int)
else:
    CLASSES = []
    y = train[TARGET].astype(float).values
K = len(CLASSES)
LOG_TARGET = TASK == 'regression' and METRIC in ('rmsle', 'mape') and (y >= 0).all()

def map_at_k(yc, P, k):
    top = np.argsort(-P, 1)[:, :k]
    return float(((top == np.asarray(yc)[:, None]) / np.arange(1, k + 1)).sum(1).mean())

def qwk(a, b):
    return skm.cohen_kappa_score(a, b, weights='quadratic')

def to_labels(p, thr=0.5):
    """model output -> predicted class codes (binary: threshold; multiclass: argmax, prior-corrected for balanced accuracy)"""
    if TASK == 'binary':
        return (p >= thr).astype(int)
    if METRIC == 'balanced_accuracy':
        return np.argmax(p / np.bincount(y, minlength=K)[None, :], 1)
    return np.argmax(p, 1)

def score(yt, p, thr=0.5):
    """the competition metric on model output: binary = P(positive), multiclass = (n, K) probabilities, regression = values"""
    if METRIC == 'auc':
        return skm.roc_auc_score(yt, p) if TASK == 'binary' else skm.roc_auc_score(yt, p, multi_class='ovr')
    if METRIC == 'logloss':
        return skm.log_loss(yt, np.clip(p, 1e-15, 1 - 1e-15), labels=list(range(max(K, 2))))
    if METRIC == 'map@k':
        P = p if p.ndim == 2 else np.c_[1 - p, p]
        return map_at_k(yt, P, TOPK or 3)
    if METRIC == 'rmse':  return skm.root_mean_squared_error(yt, p)
    if METRIC == 'rmsle': return skm.root_mean_squared_log_error(yt, np.clip(p, 0, None))
    if METRIC == 'mae':   return skm.mean_absolute_error(yt, p)
    if METRIC == 'mape':  return skm.mean_absolute_percentage_error(yt, p)
    if METRIC == 'r2':    return skm.r2_score(yt, p)
    lab = to_labels(p, thr)
    return {'accuracy': skm.accuracy_score, 'balanced_accuracy': skm.balanced_accuracy_score, 'mcc': skm.matthews_corrcoef,
            'qwk': qwk, 'f1': lambda a, b: skm.f1_score(a, b, average='binary' if TASK == 'binary' else 'macro'),
            'f1_macro': lambda a, b: skm.f1_score(a, b, average='macro')}[METRIC](yt, lab)

print(f'metric {METRIC}, {"higher" if HIGHER else "lower"} is better' + ('; regression models train on log1p(target)' if LOG_TARGET else ''))
'''

SEC0_CODE = r'''
def is_text(s):   # object in pandas 2 (Kaggle), str in pandas 3
    return s.dtype == object or pd.api.types.is_string_dtype(s)
def kind(c):
    s = train[c] if c in train else test[c]
    if c == ID: return 'id'
    if c == TARGET: return 'target'
    if s.dtype == bool: return 'boolean'
    if is_text(s) or str(s.dtype) == 'category': return 'categorical'
    if pd.api.types.is_integer_dtype(s) or (s.dropna() % 1 == 0).all(): return 'numeric (integer)'
    return 'numeric (float)'
cols = pd.DataFrame([dict(column=c, role=kind(c), dtype=str(train[c].dtype), unique=train[c].nunique(),
                          missing_pct=round(100 * train[c].isna().mean(), 2), example=train[c].iloc[0]) for c in train.columns])
display(cols)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
ax[0].barh(['sample_submission', 'test', 'train'], [len(sample), len(test), len(train)], color=['#999', '#e08214', '#2166ac'])
for i, v in enumerate([len(sample), len(test), len(train)]): ax[0].text(v, i, f' {v:,}', va='center')
ax[0].set_title('rows per file'); ax[0].set_xlim(0, len(train) * 1.25)
kc = cols['role'].value_counts(); ax[1].barh(kc.index, kc.values); ax[1].set_title('columns by role')
plt.tight_layout(); plt.show()
print('train, first rows:'); display(train.head(5))
print('test, first rows:'); display(test.head(3))
print('sample_submission, first rows (the format we must write):'); display(sample.head(3))
'''

# ---- metric counterexamples: one per metric family ---------------------------------------------------------------
DEMO = {}
DEMO["auc"] = (
"""**AUC is the chance that a random positive gets a higher score than a random negative.**
Only the *order* of the predictions matters.
The counterexample below shows a model with high accuracy and no value, and three different scales that all score the same AUC.""",
r'''
rng = np.random.default_rng(0)
rate = y.mean() if TASK == 'binary' else 0.1
yt = (rng.random(20_000) < rate).astype(int)
good = yt + rng.normal(0, 0.7, yt.size)
print(f"1. predict 0 for everyone: accuracy {np.mean(yt == 0):.3f}, AUC {skm.roc_auc_score(yt, np.zeros(yt.size)):.3f}  (high accuracy, no ranking)")
print(f"2. same order, different scale: raw {skm.roc_auc_score(yt, good):.4f}, exp() {skm.roc_auc_score(yt, np.exp(good)):.4f}, "
      f"rank {skm.roc_auc_score(yt, rankdata(good)):.4f}, 0.8 + x/1e6 {skm.roc_auc_score(yt, 0.8 + good / 1e6):.4f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for s, lab in [(good, 'decent model'), (rng.normal(size=yt.size), 'random')]:
    f, t, _ = skm.roc_curve(yt, s); ax[0].plot(f, t, label=f'{lab} (AUC {skm.roc_auc_score(yt, s):.3f})')
ax[0].plot([0, 1], [0, 1], 'k:', lw=1); ax[0].set_xlabel('false positive rate'); ax[0].set_ylabel('true positive rate'); ax[0].legend(); ax[0].set_title('ROC curve')
ax[1].hist(good[yt == 0], 60, alpha=.6, density=True, label='negative'); ax[1].hist(good[yt == 1], 60, alpha=.6, density=True, label='positive')
ax[1].set_title('AUC = P(positive score > negative score)'); ax[1].legend(); plt.tight_layout(); plt.show()
''',
"""What this means here:

- Class imbalance needs no resampling for AUC.
- Blends can average ranks; scale differences between models do not matter.""")

DEMO["logloss"] = (
"""**Log loss charges -log(p) for the probability p given to the true class.**
One confident mistake costs more than many small hedges.
The counterexample: model A is right more often than model B and still loses on log loss.""",
r'''
p = np.linspace(0.001, 1, 400)
n = 1000
a_right, a_wrong = 0.99, 0.0001            # A: 97% right with 0.99, 3% wrong with 0.0001 on the true class
ll_a = -(0.97 * np.log(a_right) + 0.03 * np.log(a_wrong)); ll_b = -np.log(0.75)   # B: always 0.75 on the true class
print(f"model A: top-class accuracy 0.97, log loss {ll_a:.3f}")
print(f"model B: top-class accuracy 1.00 but only 0.75 sure, log loss {ll_b:.3f}")
print(f"clipping A's worst case to 0.01 gives {-(0.97*np.log(a_right) + 0.03*np.log(0.01)):.3f}: never predict exactly 0")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(p, -np.log(p)); ax.set_xlabel('probability given to the true class'); ax.set_ylabel('loss')
ax.set_title('log loss per row: -log(p)'); ax.set_ylim(0, 8); plt.tight_layout(); plt.show()
''',
"""What this means here:

- Probabilities must be calibrated; GBDTs trained on log loss already are.
- Blend probabilities, not ranks.""")

DEMO["rmse"] = (
"""**RMSE squares each error before averaging, so one large error outweighs many small ones.**
The counterexample: two models with the same mean absolute error and very different RMSE.""",
r'''
e1 = np.full(100, 2.0)                       # 100 errors of 2
e2 = np.r_[np.zeros(99), 200.0]              # 99 perfect rows and one error of 200
for name, e in [('steady', e1), ('one outlier', e2)]:
    print(f"{name:12s}: MAE {np.abs(e).mean():.2f}, RMSE {np.sqrt((e ** 2).mean()):.2f}")
tv = y if TASK == 'regression' else np.random.default_rng(0).normal(size=1000)
c = np.linspace(np.percentile(tv, 1), np.percentile(tv, 99), 200)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(c, [np.sqrt(((tv - k) ** 2).mean()) for k in c]); ax.axvline(tv.mean(), color='k', ls=':', label=f'mean {tv.mean():.3g}')
ax.set_xlabel('constant prediction'); ax.set_ylabel('RMSE on train'); ax.set_title('RMSE is minimised by the mean'); ax.legend(); plt.tight_layout(); plt.show()
''',
"""What this means here:

- The best constant is the mean, so the target's tails matter.
- Train with squared error (the default for all three models).""")

DEMO["rmsle"] = (
"""**RMSLE is RMSE on log(1 + value): it scores relative error, not absolute error.**
The counterexample: the same absolute error of 10 is a disaster on a small value and nothing on a large one.""",
r'''
for t, p in [(20, 30), (2000, 2010), (2000, 3000)]:
    print(f"true {t:5d}, predicted {p:5d}: absolute error {abs(p - t):5d}, log error {abs(np.log1p(p) - np.log1p(t)):.3f}")
print("so: train on log1p(target) with squared error, then predict expm1(); the model then optimises exactly this metric")
tv = y if TASK == 'regression' else np.random.default_rng(0).lognormal(3, 1, 5000)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].hist(tv, 80); ax[0].set_title('target'); ax[1].hist(np.log1p(np.clip(tv, 0, None)), 80, color='#e08214'); ax[1].set_title('log1p(target): what RMSLE sees')
plt.tight_layout(); plt.show()
''',
"""What this means here:

- Never predict a negative value: it is clipped to 0 here.
- Under-predictions cost slightly more than over-predictions of the same size.""")

DEMO["mae"] = (
"""**MAE averages absolute errors, so it is minimised by the median, not the mean.**
The counterexample: on a skewed target the mean is the wrong constant.""",
r'''
tv = y if TASK == 'regression' else np.random.default_rng(0).lognormal(0, 1, 5000)
c = np.linspace(np.percentile(tv, 1), np.percentile(tv, 99), 200)
mae = [np.abs(tv - k).mean() for k in c]
print(f"constant = mean {tv.mean():.4g}: MAE {np.abs(tv - tv.mean()).mean():.4g}; constant = median {np.median(tv):.4g}: MAE {np.abs(tv - np.median(tv)).mean():.4g}")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(c, mae); ax.axvline(np.median(tv), color='k', ls=':', label='median'); ax.axvline(tv.mean(), color='r', ls=':', label='mean')
ax.set_xlabel('constant prediction'); ax.set_ylabel('MAE on train'); ax.legend(); ax.set_title('MAE is minimised by the median'); plt.tight_layout(); plt.show()
''',
"""What this means here:

- The models train with an absolute-error objective, not squared error.""")

DEMO["mape"] = (
"""**MAPE averages |error| / true value: it punishes over-prediction more than under-prediction.**
The counterexample: the same factor of 2 costs 50% one way and 100% the other way.""",
r'''
for t, p in [(100, 50), (50, 100), (1, 2), (1000, 1001)]:
    print(f"true {t:5d}, predicted {p:5d}: percentage error {abs(p - t) / t:.0%}")
r = np.linspace(0.2, 3, 300)
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(r, np.abs(r - 1)); ax.axvline(1, color='k', ls=':')
ax.set_xlabel('predicted / true'); ax.set_ylabel('MAPE of the row'); ax.set_title('under-predicting is capped at 100%'); plt.tight_layout(); plt.show()
''',
"""What this means here:

- Rows with tiny true values dominate.
- Here the models train on log1p(target), which scores relative error; a lower-than-mean prediction is often better.""")

DEMO["r2"] = (
"""**R2 = 1 - (squared error of the model) / (squared error of predicting the mean).**
The counterexample: a model with perfect correlation can still score below zero.""",
r'''
rng = np.random.default_rng(0); t = rng.normal(10, 2, 2000)
for name, p in [('mean', np.full_like(t, t.mean())), ('perfect order, scale x3', 10 + 3 * (t - 10)), ('true + noise', t + rng.normal(0, 1, t.size))]:
    print(f"{name:24s}: R2 {skm.r2_score(t, p):+.3f}, correlation {np.corrcoef(t, p)[0, 1] if p.std() > 0 else 0:.3f}")
fig, ax = plt.subplots(figsize=(5, 3.5)); ax.scatter(t[:300], 10 + 3 * (t[:300] - 10), s=6, label='scale x3: R2 < 0'); ax.plot(t, t, 'k:', label='y = x')
ax.set_xlabel('true'); ax.set_ylabel('predicted'); ax.legend(); plt.tight_layout(); plt.show()
''',
"""What this means here:

- R2 is RMSE in disguise: the ranking of models is the same; train with squared error.""")

DEMO["accuracy"] = (
"""**Accuracy is the share of rows with the right label.**
The counterexample: always predicting the most common class already scores its share.""",
r'''
counts = pd.Series(train[TARGET]).value_counts(normalize=True)
print(f"predict {counts.index[0]!r} for every row: accuracy {counts.iloc[0]:.4f}  <- the bar every model must beat")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.barh(counts.index.astype(str)[::-1], counts.values[::-1]); ax.set_title('class shares = accuracy of each constant guess')
plt.tight_layout(); plt.show()
''',
"""What this means here:

- Only the predicted label counts; for two classes the threshold is tuned on the out-of-fold predictions.""")

DEMO["balanced_accuracy"] = (
"""**Balanced accuracy is the mean recall over classes: every class counts the same, however rare.**
The counterexample: the majority-class guess scores high accuracy and only 1 / (number of classes) here.""",
r'''
counts = pd.Series(train[TARGET]).value_counts(normalize=True)
k = len(counts)
print(f"predict {counts.index[0]!r} for every row: accuracy {counts.iloc[0]:.4f}, balanced accuracy {1 / k:.4f}")
print("so: divide each predicted class probability by that class's share before taking the argmax (prior correction)")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.barh(counts.index.astype(str)[::-1], counts.values[::-1]); ax.axvline(1 / k, color='k', ls=':', label='equal weight per class')
ax.legend(); ax.set_title('class shares: balanced accuracy weights each bar equally'); plt.tight_layout(); plt.show()
''',
"""What this means here:

- Rare classes are worth as much as common ones; the prior correction trades some accuracy for recall on rare classes.""")

DEMO["f1"] = (
"""**F1 is the harmonic mean of precision and recall on the positive class (macro F1: the mean over classes).**
The counterexample: "everything is positive" has recall 1 and still a poor F1.""",
r'''
counts = pd.Series(y).value_counts(normalize=True).sort_index()
yt = y[:50_000]
allpos = np.ones_like(yt) if TASK == 'binary' else np.full_like(yt, counts.idxmax())
print(f"predict the {'positive' if TASK == 'binary' else 'majority'} class everywhere: F1 {skm.f1_score(yt, allpos, average='binary' if TASK == 'binary' else 'macro'):.4f}, accuracy {skm.accuracy_score(yt, allpos):.4f}")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.bar(counts.index.astype(str), counts.values); ax.set_title('class shares'); plt.tight_layout(); plt.show()
''',
"""What this means here:

- For two classes the threshold is tuned on out-of-fold predictions; 0.5 is rarely best for F1.""")
DEMO["f1_macro"] = DEMO["f1"]
DEMO["mcc"] = (
"""**MCC is the correlation between predicted and true labels: 0 for any constant guess, 1 for perfect.**
The counterexample: the majority-class guess has high accuracy and MCC 0.""",
DEMO["accuracy"][1] + r'''print(f"MCC of that constant guess: {skm.matthews_corrcoef(y[:50_000], np.zeros(min(len(y), 50_000), int)):.3f}")
''',
"""What this means here:

- For two classes the threshold is tuned on out-of-fold predictions.""")

DEMO["map@k"] = (
"""**MAP@K: list K labels per row; a hit in place 1 scores 1, in place 2 scores 1/2, in place 3 scores 1/3, a miss scores 0.**
The counterexample: always listing the K most common classes already scores well; the order inside the list matters.""",
r'''
k = TOPK or 3
counts = pd.Series(y).value_counts(normalize=True)
fixed = counts.index[:k].tolist()
s_fixed = sum(counts.get(c, 0) / (i + 1) for i, c in enumerate(fixed)); s_rev = sum(counts.get(c, 0) / (i + 1) for i, c in enumerate(fixed[::-1]))
print(f"always list the {k} most common classes, most common first: MAP@{k} {s_fixed:.4f}; same {k} in reverse order: {s_rev:.4f}")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.bar([f'place {i + 1}' for i in range(k)] + ['missing'], [1 / (i + 1) for i in range(k)] + [0])
ax.set_ylabel('score of the row'); ax.set_title(f'MAP@{k}: what one row scores'); plt.tight_layout(); plt.show()
''',
"""What this means here:

- Predict class probabilities, then write the K most likely classes in order.""")

DEMO["qwk"] = (
"""**Quadratic weighted kappa scores ordered classes: being off by 3 costs 9 times as much as being off by 1.**
The counterexample: two models with the same accuracy and very different kappa.""",
r'''
rng = np.random.default_rng(0); t = rng.integers(0, 5, 5000)
near = np.where(rng.random(t.size) < 0.3, np.clip(t + rng.choice([-1, 1], t.size), 0, 4), t)
far = np.where(rng.random(t.size) < 0.3, (t + 3) % 5, t)
for name, p in [('wrong by 1', near), ('wrong by 3', far)]:
    print(f"{name}: accuracy {skm.accuracy_score(t, p):.3f}, QWK {qwk(t, p):.3f}")
fig, ax = plt.subplots(figsize=(5, 3.2)); d = np.arange(5); ax.bar(d, d ** 2); ax.set_xlabel('|predicted - true|'); ax.set_ylabel('relative cost'); plt.tight_layout(); plt.show()
''',
"""What this means here:

- The class order matters; this baseline takes the argmax and leaves threshold tuning for later.""")

EDA_TARGET = r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
if TASK == 'regression':
    ax[0].hist(y, 80); ax[0].set_title(f'{TARGET}: mean {y.mean():.4g}, median {np.median(y):.4g}, skew {pd.Series(y).skew():.2f}')
    if (y >= 0).all(): ax[1].hist(np.log1p(y), 80, color='#e08214'); ax[1].set_title(f'log1p({TARGET})')
    else: ax[1].boxplot(y, vert=False); ax[1].set_title('box plot')
    print(pd.Series(y).describe().round(4).to_string())
else:
    vc = train[TARGET].value_counts()
    ax[0].barh(vc.index.astype(str)[::-1], vc.values[::-1]); ax[0].set_title(f'{TARGET}: counts')
    for i, v in enumerate(vc.values[::-1]): ax[0].text(v, i, f' {v / len(train):.2%}', va='center')
    ax[1].pie(vc.values, labels=vc.index.astype(str), autopct='%1.1f%%'); ax[1].set_title('shares')
    print(f'{K} classes; smallest class {vc.min():,} rows ({vc.min() / len(train):.2%}); missing target rows {train[TARGET].isna().sum()}')
plt.tight_layout(); plt.show()
'''

EDA_FEATURES = r'''
feats = [c for c in test.columns if c != ID]
S = train.sample(min(EDA_ROWS, len(train)), random_state=0); ST = test.sample(min(EDA_ROWS, len(test)), random_state=0)
ys = (y[train.index.get_indexer(S.index)])

def is_cat(c): return kind(c) in ('categorical', 'boolean')
def assoc(c):
    """single-feature association with the target (in-sample, on the EDA sample): binary AUC, regression |Spearman|, multiclass mutual information"""
    x = S[c]
    if is_cat(c) or is_text(x):
        x = x.astype(str).map(pd.Series(ys, index=S.index).groupby(x.astype(str)).mean()) if TASK != 'multiclass' else x.astype(str).astype('category').cat.codes
    x = pd.to_numeric(x, errors='coerce'); ok = x.notna().values
    if ok.sum() < 10 or x[ok].nunique() < 2: return np.nan
    if TASK == 'binary': a = skm.roc_auc_score(ys[ok], x[ok]); return max(a, 1 - a)
    if TASK == 'regression': return abs(spearmanr(x[ok], ys[ok]).statistic)
    from sklearn.feature_selection import mutual_info_classif
    return float(mutual_info_classif(x[ok].values.reshape(-1, 1), ys[ok], discrete_features=is_cat(c), random_state=0)[0])

def shift(c):
    """train vs test: KS statistic for numeric columns, total variation distance of the value shares for categorical ones"""
    if is_cat(c) or S[c].nunique() <= 30:
        a = S[c].astype(str).value_counts(normalize=True); b = ST[c].astype(str).value_counts(normalize=True)
        return 0.5 * a.subtract(b, fill_value=0).abs().sum()
    return ks_2samp(S[c].dropna(), ST[c].dropna()).statistic

def looks_categorical(c):
    s = train[c]
    if not pd.api.types.is_numeric_dtype(s) or s.dtype == bool: return False
    return s.nunique() <= 50

ftab = pd.DataFrame([dict(feature=c, kind=kind(c), unique_train=train[c].nunique(), unique_test=test[c].nunique(),
                          missing_train_pct=round(100 * train[c].isna().mean(), 2), missing_test_pct=round(100 * test[c].isna().mean(), 2),
                          top_value_share=round(train[c].value_counts(normalize=True, dropna=False).iloc[0], 3),
                          numeric_but_categorical=looks_categorical(c), train_test_shift=round(shift(c), 4),
                          association=round(assoc(c), 4)) for c in feats]).sort_values('association', ascending=False)
ASSOC = {'binary': 'AUC of the feature alone', 'regression': '|Spearman| with the target', 'multiclass': 'mutual information with the target'}[TASK]
print(f'association = {ASSOC} (in-sample, {len(S):,} rows); train_test_shift = KS statistic (numeric) or total variation distance (categorical)')
display(ftab.reset_index(drop=True))
'''

EDA_DIST = r'''
show = ftab['feature'].tolist()[:MAX_FEATURE_PLOTS]
nc = 4; nr = int(np.ceil(len(show) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(16, 2.6 * nr)); axs = np.atleast_1d(axs).ravel()
for ax, c in zip(axs, show):
    if is_cat(c) or S[c].nunique() <= 30:
        a = S[c].astype(str).value_counts(normalize=True).head(15); b = ST[c].astype(str).value_counts(normalize=True).reindex(a.index).fillna(0)
        xs = np.arange(len(a)); ax.bar(xs - 0.2, a.values, 0.4, label='train'); ax.bar(xs + 0.2, b.values, 0.4, label='test')
        ax.set_xticks(xs); ax.set_xticklabels([s[:10] for s in a.index], rotation=60, fontsize=6)
    else:
        lo, hi = pd.concat([S[c], ST[c]]).quantile([0.005, 0.995])
        ax.hist(S[c].clip(lo, hi).dropna(), 50, density=True, alpha=.55, label='train'); ax.hist(ST[c].clip(lo, hi).dropna(), 50, density=True, alpha=.55, label='test')
    r = ftab.set_index('feature').loc[c]
    ax.set_title(f"{c[:28]}\nshift {r.train_test_shift:.3f}, assoc {r.association:.3f}", fontsize=7)
for ax in axs[len(show):]: ax.axis('off')
axs[0].legend(fontsize=7); plt.suptitle('every feature: train (blue) vs test (orange)', y=1.0); plt.tight_layout(); plt.show()
if len(feats) > MAX_FEATURE_PLOTS: print(f'{len(feats) - MAX_FEATURE_PLOTS} more features not plotted (MAX_FEATURE_PLOTS)')
'''

EDA_MISSING = r'''
fig, ax = plt.subplots(1, 2, figsize=(14, max(3, 0.22 * len(feats))))
m = ftab.set_index('feature')[['missing_train_pct', 'missing_test_pct']].sort_values('missing_train_pct')
if (m.values > 0).any():
    m.plot.barh(ax=ax[0]); ax[0].set_title('missing values, % of rows')
else:
    ax[0].text(0.5, 0.5, 'no missing values in train or test', ha='center', va='center', fontsize=12); ax[0].axis('off')
cd = ftab.set_index('feature')['unique_train'].sort_values()
ax[1].barh(cd.index, cd.values, color=['#e08214' if v else '#2166ac' for v in ftab.set_index('feature').loc[cd.index, 'numeric_but_categorical']])
ax[1].set_xscale('log'); ax[1].set_title('cardinality (distinct values, log scale); orange = numeric with <= 50 values')
ax[1].tick_params(axis='y', labelsize=7); plt.tight_layout(); plt.show()
print(f"missing cells: train {int(train[feats].isna().sum().sum()):,}, test {int(test[feats].isna().sum().sum()):,}")
'''

EDA_TARGET_BY = r'''
top = ftab['feature'].tolist()[:8]
fig, axs = plt.subplots(2, 4, figsize=(16, 6)); axs = axs.ravel()
df = S[top].copy(); df['_y'] = ys
for ax, c in zip(axs, top):
    g = df[c].astype(str) if (is_cat(c) or df[c].nunique() <= 30) else pd.qcut(df[c], 10, duplicates='drop').astype(str)
    if TASK == 'multiclass':
        ct = pd.crosstab(g, df['_y'], normalize='index'); ct.columns = [str(CLASSES[i])[:12] for i in ct.columns]
        ct.head(15).plot.bar(stacked=True, ax=ax, legend=ax is axs[0], width=0.9)
    else:
        r = df.groupby(g)['_y'].mean().head(20); ax.bar(range(len(r)), r.values); ax.axhline(ys.mean(), color='k', ls=':', lw=1)
        ax.set_xticks(range(len(r))); ax.set_xticklabels([s[:10] for s in r.index], rotation=60, fontsize=6)
    ax.set_title(f'{"class share" if TASK == "multiclass" else "mean target"} by {c[:24]}', fontsize=8)
for ax in axs[len(top):]: ax.axis('off')
plt.tight_layout(); plt.show()
'''

EDA_NUMCAT = r'''
nc_cols = ftab.loc[ftab['numeric_but_categorical'], 'feature'].tolist()
print(f'{len(nc_cols)} numeric columns with <= 50 distinct values (candidates for categorical treatment): {nc_cols}')
for c in nc_cols[:20]:
    vals = np.sort(train[c].dropna().unique())
    print(f"  {c}: {len(vals)} values, {'integers' if (vals % 1 == 0).all() else 'floats'}, e.g. {vals[:8].tolist()}")
if nc_cols:
    show = nc_cols[:8]
    fig, axs = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3), squeeze=False); axs = axs.ravel()
    df = S[show].copy(); df['_y'] = ys
    for ax, c in zip(axs, show):
        r = df.groupby(c)['_y'].agg(['mean', 'size']) if TASK != 'multiclass' else df.groupby(c)['_y'].agg(lambda v: v.value_counts(normalize=True).iloc[0]).to_frame('mean')
        ax.plot(r.index, r['mean'], 'o-'); ax.set_title(f'{c[:22]}: {"mean target" if TASK != "multiclass" else "top-class share"}', fontsize=8)
    plt.tight_layout(); plt.show()
else:
    fig, ax = plt.subplots(figsize=(5, 1.2)); ax.text(0.5, 0.5, 'no numeric column has <= 50 values', ha='center'); ax.axis('off'); plt.show()
'''

EDA_CORR = r'''
num = [c for c in ftab['feature'] if not is_cat(c) and pd.api.types.is_numeric_dtype(S[c])][:40]
cm = S[num].assign(**({'TARGET': ys} if TASK != 'multiclass' else {})).corr(method='spearman')
fig, ax = plt.subplots(figsize=(min(16, 2 + 0.45 * len(cm)), min(13, 1.5 + 0.4 * len(cm))))
sns.heatmap(cm, cmap='RdBu_r', center=0, vmin=-1, vmax=1, ax=ax, annot=len(cm) <= 16, fmt='.2f', annot_kws={'fontsize': 6})
ax.set_title('Spearman correlation, numeric features' + (' + target' if TASK != 'multiclass' else '')); plt.tight_layout(); plt.show()
pairs = cm.where(np.triu(np.ones(cm.shape, bool), 1)).stack().abs().sort_values(ascending=False)
print('strongest pairs:'); print(pairs.head(10).round(3).to_string())
'''

EDA_ADV = r'''
import lightgbm as lgb
drop = [c for c in feats if is_text(train[c]) and train[c].nunique() > 0.5 * len(train)]
if drop: print('dropped as id-like text (more distinct values than half the rows):', drop)
FEATS = [c for c in feats if c not in drop]
CATS = [c for c in FEATS if is_text(train[c]) or str(train[c].dtype) == 'category']
def as_str(s):   # missing -> 'NA' (pandas 3 keeps NaN through astype(str))
    return s.astype(object).where(s.notna(), 'NA').astype(str)
def prep(df):
    d = df[FEATS].copy()
    for c in FEATS:
        if d[c].dtype == bool: d[c] = d[c].astype(int)
    for c in CATS:
        d[c] = pd.Categorical(as_str(d[c]), categories=sorted(set(as_str(train[c])) | set(as_str(test[c]))))
    return d
X, XT = prep(train), prep(test)
ia = np.random.default_rng(0).permutation(len(X))[:ADV_ROWS]; ib = np.random.default_rng(1).permutation(len(XT))[:ADV_ROWS]
adv = pd.concat([X.iloc[ia], XT.iloc[ib]]); adv_y = np.r_[np.zeros(len(ia)), np.ones(len(ib))]
a_oof = np.zeros(len(adv)); imp = np.zeros(len(FEATS))
for tr_i, va_i in StratifiedKFold(3, shuffle=True, random_state=0).split(adv, adv_y):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, n_jobs=THREADS, verbose=-1).fit(adv.iloc[tr_i], adv_y[tr_i])
    a_oof[va_i] = m.predict_proba(adv.iloc[va_i])[:, 1]; imp += m.feature_importances_
ADV_AUC = skm.roc_auc_score(adv_y, a_oof)
print(f'adversarial AUC train vs test: {ADV_AUC:.4f}  (0.5 = indistinguishable; above ~0.55, CV may not predict the leaderboard)')
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].hist(a_oof[adv_y == 0], 60, alpha=.6, density=True, label='train rows'); ax[0].hist(a_oof[adv_y == 1], 60, alpha=.6, density=True, label='test rows')
ax[0].set_title(f'P(row is from test), out of fold: AUC {ADV_AUC:.4f}'); ax[0].legend()
s = pd.Series(imp, FEATS).sort_values().tail(15); ax[1].barh(s.index, s.values); ax[1].set_title('which features tell train from test (split counts)')
plt.tight_layout(); plt.show()
'''

ORIG = r'''
print(CFG['original']['sentence'] or 'The data page names no source dataset.')
cand = pd.DataFrame(CFG['original']['candidates'])
display(cand if len(cand) else pd.DataFrame([{'name': 'no candidate found', 'url': '', 'source': ''}]))
'''

MODELS_MD = """## 3. Three gradient-boosted tree models

```
train --{n} folds{strat}--> LightGBM --+
                        --> XGBoost  --+--> out-of-fold predictions --> blend weights (grid on OOF) --> submission.csv
                        --> CatBoost --+
```

- Each model sees the same folds, so their out-of-fold (OOF) predictions are comparable.
- Each fold stops early on its own validation rows.
- Categorical columns use each library's native categorical handling.
- No feature engineering: this is the baseline every later idea is measured against.
- OOF and test predictions are saved as `oof_<model>.npy` and `test_<model>.npy`.
"""

FOLD = r'''
FOLDS = list((StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED) if TASK != 'regression' else KFold(N_FOLDS, shuffle=True, random_state=SEED)).split(X, y))
yfit = np.log1p(y) if LOG_TARGET else y
back = (lambda p: np.expm1(p).clip(0, None)) if LOG_TARGET else (lambda p: p)
oof, pred, secs, fold_scores = {}, {}, {}, {}

def out(m, Z):
    if TASK == 'binary': return m.predict_proba(Z)[:, 1]
    if TASK == 'multiclass': return m.predict_proba(Z)
    return back(m.predict(Z))

def run(name, fit):
    t0 = time.time(); shape = (len(X), K) if TASK == 'multiclass' else (len(X),)
    o = np.zeros(shape); p = np.zeros((len(XT),) + shape[1:]); fold_scores[name] = []
    for k, (tr_i, va_i) in enumerate(FOLDS):
        m = fit(tr_i, va_i)
        o[va_i] = out(m, Xm(name).iloc[va_i]); p += out(m, Xm(name, test=True)) / len(FOLDS)
        fold_scores[name].append(score(y[va_i], o[va_i]))
        print(f'  {name} fold {k}: {METRIC} {fold_scores[name][-1]:.5f}', flush=True)
    oof[name], pred[name], secs[name] = o, p, time.time() - t0
    np.save(OUT / f'oof_{name}.npy', o); np.save(OUT / f'test_{name}.npy', p)
    print(f'{name}: OOF {METRIC} {score(y, o):.5f}  ({secs[name] / 60:.1f} min)')

Xc, XTc = X.copy(), XT.copy()          # CatBoost wants strings for categoricals
for c in CATS: Xc[c] = Xc[c].astype(str); XTc[c] = XTc[c].astype(str)
def Xm(name, test=False):
    return (XTc if test else Xc) if name == 'CatBoost' else (XT if test else X)
'''

LGB = r'''
def fit_lgb(tr_i, va_i):
    kw = dict(n_estimators=MAX_ROUNDS, learning_rate=LR, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.7, reg_lambda=1.0, n_jobs=THREADS, verbose=-1, random_state=SEED)
    m = lgb.LGBMRegressor(objective='l1' if METRIC == 'mae' else 'l2', **kw) if TASK == 'regression' else lgb.LGBMClassifier(**kw)
    m.fit(X.iloc[tr_i], yfit[tr_i], eval_set=[(X.iloc[va_i], yfit[va_i])], callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return m
run('LightGBM', fit_lgb)
'''

XGB = r'''
import xgboost as xgb
def fit_xgb(tr_i, va_i):
    kw = dict(n_estimators=MAX_ROUNDS, learning_rate=LR, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
              tree_method='hist', enable_categorical=True, max_cat_to_onehot=1, early_stopping_rounds=EARLY_STOP, n_jobs=THREADS, random_state=SEED)
    m = (xgb.XGBRegressor(objective='reg:absoluteerror' if METRIC == 'mae' else 'reg:squarederror', **kw) if TASK == 'regression'
         else xgb.XGBClassifier(**kw))
    m.fit(X.iloc[tr_i], yfit[tr_i], eval_set=[(X.iloc[va_i], yfit[va_i])], verbose=False)
    return m
run('XGBoost', fit_xgb)
'''

CAT = r'''
from catboost import CatBoostClassifier, CatBoostRegressor
def fit_cat(tr_i, va_i):
    kw = dict(iterations=CAT_ITERS, learning_rate=CAT_LR, depth=6, od_type='Iter', od_wait=EARLY_STOP, thread_count=THREADS,
              verbose=0, cat_features=CATS, random_seed=SEED, train_dir=str(OUT / 'catboost_info'))
    m = (CatBoostRegressor(loss_function='MAE' if METRIC == 'mae' else 'RMSE', **kw) if TASK == 'regression'
         else CatBoostClassifier(loss_function='MultiClass' if TASK == 'multiclass' else 'Logloss', **kw))
    m.fit(Xc.iloc[tr_i], yfit[tr_i], eval_set=(Xc.iloc[va_i], yfit[va_i]))
    return m
run('CatBoost', fit_cat)
'''

FOLD_PLOT = r'''
names = list(oof)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
for n in names: ax[0].plot(range(N_FOLDS), fold_scores[n], 'o-', label=n)
ax[0].set_xlabel('fold'); ax[0].set_ylabel(METRIC); ax[0].set_title('score per fold'); ax[0].legend()
ax[1].bar(names, [secs[n] / 60 for n in names], color='#999'); ax[1].set_ylabel('minutes'); ax[1].set_title('training time, all folds')
plt.tight_layout(); plt.show()
display(pd.DataFrame({n: [score(y, oof[n]), np.std(fold_scores[n]), secs[n] / 60] for n in names}, index=[f'OOF {METRIC}', 'fold std', 'minutes']).T.round(5))
'''

BLEND_MD = """## 4. Blend

The blend weights are chosen on the OOF predictions, on a grid of 0.05 steps over the three models (weights sum to 1).
For AUC the models are blended as ranks, because AUC only sees order.
For labels (accuracy, F1, MCC on two classes) the decision threshold is then tuned on the same OOF predictions.
The OOF score of the chosen blend is slightly optimistic: the weights were picked on the same rows.
"""

BLEND = r'''
def norm(a): return rankdata(a) / len(a) if METRIC == 'auc' and TASK == 'binary' else a
R = {n: norm(oof[n]) for n in names}; RT = {n: norm(pred[n]) for n in names}
grid = [(a / 20, b / 20, (20 - a - b) / 20) for a in range(21) for b in range(21 - a)]
res = []
for w in grid:
    b = sum(wi * R[n] for wi, n in zip(w, names))
    res.append((score(y, b), w))
res.sort(key=lambda r: r[0], reverse=HIGHER)
BEST, W = res[0]
EQUAL = score(y, sum(R[n] for n in names) / len(names))
print('weights', dict(zip(names, W)), f'| blend OOF {METRIC} {BEST:.5f} | equal weights {EQUAL:.5f} | best single {max(score(y, oof[n]) for n in names) if HIGHER else min(score(y, oof[n]) for n in names):.5f}')
blend_oof = sum(wi * R[n] for wi, n in zip(W, names)); blend_test = sum(wi * RT[n] for wi, n in zip(W, names))
THR = 0.5
if TASK == 'binary' and METRIC in ('accuracy', 'f1', 'f1_macro', 'mcc', 'balanced_accuracy'):
    ts = np.linspace(0.02, 0.98, 97); sc = [score(y, blend_oof, t) for t in ts]
    THR = float(ts[int(np.argmax(sc))]); BEST = max(sc)
    print(f'threshold tuned on OOF: {THR:.2f} gives {METRIC} {BEST:.5f} (0.5 gives {score(y, blend_oof, 0.5):.5f})')
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
vals = [score(y, oof[n]) for n in names] + [EQUAL, BEST]
labs = names + ['equal blend', 'chosen blend']
ax[0].bar(labs, vals, color=['#2166ac'] * len(names) + ['#999', '#e08214']); ax[0].set_ylim(min(vals) - 0.02 * abs(min(vals)) - 1e-9, max(vals) + 0.02 * abs(max(vals)) + 1e-9)
ax[0].set_title(f'OOF {METRIC} ({"higher" if HIGHER else "lower"} is better)'); ax[0].tick_params(axis='x', rotation=20)
ax[1].bar(names, W, color='#e08214'); ax[1].set_ylim(0, 1); ax[1].set_title('blend weights')
plt.tight_layout(); plt.show()
'''

SUBMIT = r'''
def write_submission(p):
    sub = pd.DataFrame({ID: test[ID].values})
    tcols = [c for c in sample.columns if c != ID]
    if SUB_FORMAT == 'prob':
        sub[tcols[0]] = p
    elif SUB_FORMAT == 'value':
        sub[tcols[0]] = p
    elif SUB_FORMAT == 'topk':
        top = np.argsort(-p, 1)[:, :TOPK]
        sub[tcols[0]] = [' '.join(str(CLASSES[j]) for j in row) for row in top]
    elif SUB_FORMAT == 'probcols':
        for c in tcols:   # sample columns may be the class names or '<prefix>_<class>'
            j = next(i for i, k in enumerate(CLASSES) if str(k) == c or c.endswith('_' + str(k)))
            sub[c] = p[:, j]
    else:   # label
        lab = to_labels(p, THR)
        sub[tcols[0]] = np.asarray(CLASSES, dtype=object)[lab]
        if pd.api.types.is_numeric_dtype(sample[tcols[0]]): sub[tcols[0]] = pd.to_numeric(sub[tcols[0]])
    sub = sample[[ID]].merge(sub, on=ID, how='left')
    assert list(sub.columns) == list(sample.columns), (list(sub.columns), list(sample.columns))
    assert len(sub) == len(sample) and (sub[ID].values == sample[ID].values).all() and not sub.isna().any().any()
    return sub
sub = write_submission(blend_test)
sub.to_csv(OUT / 'submission.csv', index=False)
CV = dict(slug=SLUG, metric=METRIC, higher_is_better=HIGHER, blend=round(float(BEST), 6), weights=dict(zip(names, W)), threshold=THR,
          models={n: round(float(score(y, oof[n])), 6) for n in names}, adversarial_auc=round(float(ADV_AUC), 4),
          minutes=round((time.time() - T0) / 60, 1))
(OUT / 'cv.json').write_text(json.dumps(CV, indent=2))
print(f'wrote {OUT / "submission.csv"} {sub.shape}; ids and columns match sample_submission'); display(sub.head())
fig, ax = plt.subplots(figsize=(7, 3))
tcol = [c for c in sample.columns if c != ID][0]
if SUB_FORMAT in ('prob', 'value'): ax.hist(sub[tcol], 80); ax.set_title(f'submitted {tcol}')
elif SUB_FORMAT == 'probcols': sub.drop(columns=ID).mean().plot.bar(ax=ax); ax.set_title('mean submitted probability per class')
else: sub[tcol].astype(str).str.split().str[0].value_counts().plot.bar(ax=ax); ax.set_title('submitted (first) label counts')
plt.tight_layout(); plt.show()
print(json.dumps(CV, indent=1))
'''

NEXT_MD = """## 5. What next

- **Add the original dataset** to each training fold (never to validation); it often helps in synthetic playgrounds; measure it in CV.
- **Numeric columns with few values**: try them as categoricals or target-encoded inside the folds (section 2 lists them).
- **Frequency counts and pairwise interactions**, target-encoded inside each fold.
- **Tuning**: every model here runs near-default settings at learning rate 0.05; a lower rate and more rounds usually gain a little.
- **More seeds and folds** for the final blend.

Every number above was computed in this notebook.
If it helps you, an upvote is appreciated.
"""


def sentences(text):
    """one sentence per line (Alex's rule for markdown)"""
    t = re.sub(r"\s+", " ", text or "").strip()
    return "\n".join(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z*\[])", t) if s.strip())


def cells_for(cfg, title):
    metric = cfg["metric"]
    mname = METRIC_NAMES.get(metric, metric).format(k=cfg.get("topk") or 3)
    intro, demo_code, after = DEMO[metric]
    assumed = cfg["metric_source"].startswith("ASSUMED")
    data_desc = cfg.get("data_description", "")
    data_desc = re.split(r"\n#+\s*Files", data_desc)[0]
    strat = " (stratified)" if cfg["task"] != "regression" else ""
    goal = cfg.get("goal") or f"predict `{cfg['target']}`."
    fmt_text = {'prob': 'a probability per row', 'value': 'a number per row', 'label': 'a label per row',
                'topk': f"{cfg.get('topk')} labels per row, best first", 'probcols': 'one probability column per class'}[cfg['sub_format']]
    c = [
        md(f"""# {title}

{('Playground Series ' + episode(cfg['slug'])) if episode(cfg['slug']) else cfg['slug']}: {goal}
This is a day-1 notebook: everything you need before tuning anything.

0. **The problem and the data**: every column, printed rows.
1. **The metric**: {mname}, explained by a counterexample.
2. **EDA**: the target, every feature, missing values, cardinality, train vs test, correlations, numeric-looking categoricals, the original dataset.
3. **Three models**: LightGBM, XGBoost, CatBoost, {cfg.get('n_folds', 5)}-fold CV{strat}, out-of-fold predictions saved.
4. **A blend** chosen on the out-of-fold predictions, written in the sample_submission format.
"""),
        code(SETUP.replace("__CFG__", repr(json.dumps(public_cfg(cfg))))),
        code(ENCODE),
        md(f"""## 0. The problem and the data

Goal: {goal}
Target column: `{cfg['target']}`; id column: `{cfg['id_col']}`; task: {cfg['task']}; the submission holds {fmt_text}.
These were read from the files: the target is the column train.csv has and test.csv lacks; the format comes from sample_submission.csv.

{sentences(data_desc) or 'The data page was not available when this notebook was built.'}
"""),
        code(SEC0_CODE),
        md(f"""## 1. The metric: {mname}

{('**Assumption:** the evaluation page could not be read, so the metric was picked from the task type. Check the competition page.' + chr(10) + chr(10)) if assumed else ''}{intro}
"""),
        code(demo_code),
        md(after),
        md("## 2. EDA\n\n### 2.1 The target"),
        code(EDA_TARGET),
        md("### 2.2 Every feature: type, missing values, cardinality, train-vs-test shift, association with the target\n\nThe table is sorted by association, so the strongest single features come first."),
        code(EDA_FEATURES),
        md("### 2.3 Every feature's distribution, train vs test\n\nThe same order as the table; the title of each panel repeats its shift and association."),
        code(EDA_DIST),
        md("### 2.4 Missing values and cardinality"),
        code(EDA_MISSING),
        md("### 2.5 The target by the eight strongest features"),
        code(EDA_TARGET_BY),
        md("### 2.6 Numeric columns that look categorical\n\nA numeric column with few distinct values may be a code, not a quantity.\nTrees handle both, but target encoding or a categorical flag can change the result."),
        code(EDA_NUMCAT),
        md("### 2.7 Correlations"),
        code(EDA_CORR),
        md("### 2.8 Train vs test: adversarial validation\n\nA quick model tries to tell train rows from test rows.\nAn AUC near 0.5 means the two sets look alike, so CV on train should predict the leaderboard."),
        code(EDA_ADV),
        md("### 2.9 The likely original dataset (a hint only)\n\nPlayground data is generated from a real dataset.\nThe candidates below come from links on the data page and from a Kaggle dataset search on the competition's goal.\nCheck the column names before using any of them."),
        code(ORIG),
        md(MODELS_MD.format(n=cfg.get("n_folds", 5), strat=strat)),
        code(FOLD),
        code(LGB),
        code(XGB),
        code(CAT),
        code(FOLD_PLOT),
        md(BLEND_MD),
        code(BLEND),
        md("## Submission\n\nThe file is checked against sample_submission.csv: the same columns, the same ids in the same order, no missing values."),
        code(SUBMIT),
        md(NEXT_MD),
    ]
    return c


def public_cfg(cfg):
    """The config as the published notebook carries it: no local paths (the notebook finds its data itself)."""
    c = dict(cfg)
    for k in ("train", "test", "sample"):
        if c.get(k):
            c[k] = Path(c[k]).name
    c["local_data"] = "data"
    return c


def build(data_dir, slug, out_dir, pages=None, search=True):
    data_dir = Path(data_dir).resolve()
    cfg = detect.detect(data_dir, slug, pages, search=search)
    cfg["local_data"] = str(data_dir)
    cfg["n_folds"] = 5
    title = make_title(slug, cfg.get("goal", ""), cfg["target"])
    assert len(title) <= 50, title
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    name = kernel_slug(title)
    nb = nbf.v4.new_notebook()
    nb.cells = cells_for(cfg, title)
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    nbf.write(nb, out_dir / f"{name}.ipynb")
    meta = {"id": f"alexchilton/{name}", "title": title, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": False, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "keywords": ["tabular", cfg["task"], "eda", "ensembling"], "dataset_sources": [], "kernel_sources": [],
            "competition_sources": [slug], "model_sources": []}
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    print(f"wrote {out_dir / (name + '.ipynb')}  title {title!r} ({len(title)} chars)")
    print(f"target {cfg['target']!r}, id {cfg['id_col']!r}, task {cfg['task']}, format {cfg['sub_format']}, metric {cfg['metric']} <- {cfg['metric_source'][:120]}")
    return out_dir / f"{name}.ipynb", cfg, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pages", help="saved `kaggle competitions pages list --content --csv` output; default: call the CLI")
    ap.add_argument("--no-pages", action="store_true", help="do not read the pages at all (tests the metric fallback)")
    ap.add_argument("--no-search", action="store_true")
    a = ap.parse_args()
    pg = {} if a.no_pages else (detect.parse_pages_csv(Path(a.pages).read_text()) if a.pages else None)
    build(a.data_dir, a.slug, a.out, pg, search=not a.no_search)
