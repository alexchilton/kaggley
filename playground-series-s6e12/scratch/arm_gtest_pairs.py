"""S6-7 gtest-pair-keys (2026-12-12): megayak v1 idea on our 3-leaf TE LightGBM (scratch/ideas_arms.py base, OOF 0.836417,
same 5 folds seed 42, same params, same inner-fold TE smooth 20).
Arm: + 20 joint TE keys = the 20 column pairs with the largest z = (G - df) / sqrt(2 df), where G is the likelihood ratio of the
pair's full cell table against the best additive (main-effects) logistic model of that table (megayak pair_g, verbatim logic;
one-decimal columns on their integer part, columns with > 30 levels in deciles). Pairs are chosen on each outer fold's TRAINING
rows only (megayak used all labels). Joint codes = code1 * (max2 + 1) + code2, target-encoded out of fold like every other key.
WIN = OOF >= 0.836517 (+0.0001) AND an LR stack gains > 0.0001 with the member added (checked by scratch/stack_gtest_pairs.py).
Saves out/arms_s67/gtest20_{oof,test}.npy (not out/arms/, so other stack scripts do not pick it up)."""
import os
src = open("scratch/ideas_arms.py").read(); exec(src.split("for arm in sys.argv[1:]:")[0])
from itertools import combinations
FEATS = NUMS + CATS; DEC = [c for c in NUMS if not np.allclose(tr[c].values, np.round(tr[c].values))]
full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True); NTR = len(tr)
CODE = {}
for c in FEATS:
    x = full[c]
    if c in CATS: CODE[c] = x.cat.codes.values.astype(np.int64); continue
    if c in DEC: x = np.floor(x + 1e-9)
    CODE[c] = np.asarray(pd.qcut(x, 10, labels=False, duplicates="drop"), dtype=np.int64) if x.nunique() > 30 else pd.factorize(x, sort=True)[0].astype(np.int64)
print("DEC", DEC, flush=True)
def pair_g(u1, u2, yy):
    L = u2.max() + 1; k = u1 * L + u2
    s, n = np.bincount(k, weights=yy), np.bincount(k); cell = np.flatnonzero(n); s, n = s[cell], n[cell].astype(float)
    a, b = pd.factorize(cell // L)[0], pd.factorize(cell % L)[0]
    X = np.hstack([np.eye(a.max() + 1)[a][:, 1:], np.eye(b.max() + 1)[b][:, 1:]])
    m = LogisticRegression(C=1e4, solver="newton-cholesky", max_iter=100, tol=1e-10).fit(
        np.vstack([X, X]), np.r_[np.ones(len(cell)), np.zeros(len(cell))], sample_weight=np.r_[s, n - s])
    r = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(s > 0, s * np.log(s / (n * r)), 0) + np.where(n > s, (n - s) * np.log((n - s) / (n * (1 - r))), 0)
    return 2 * g.sum(), len(cell) - 1 - a.max() - b.max()
def pick(rows, k=20):
    z = []
    for c1, c2 in combinations(FEATS, 2):
        G, dof = pair_g(CODE[c1][rows], CODE[c2][rows], y[rows]); z.append(((G - dof) / np.sqrt(2 * max(dof, 1)), c1, c2))
    return sorted(z, reverse=True)[:k]
A0, B0 = tr[NUMS + CATS].copy(), te[NUMS + CATS].copy()
oof, pred = np.zeros(len(tr)), np.zeros(len(te))
for k, (a, b) in enumerate(FOLDS):
    top = pick(a); print(f"fold {k} pairs ({time.time()-T0:.0f}s): " + "; ".join(f"{c1}x{c2} z{z:.0f}" for z, c1, c2 in top), flush=True)
    A, B = A0.copy(), B0.copy(); te_cols = list(NUMS)
    for z, c1, c2 in top:
        j = CODE[c1] * (CODE[c2].max() + 1) + CODE[c2]; n_ = f"j_{c1}__{c2}"
        A[n_], B[n_] = j[:NTR], j[NTR:]; te_cols.append(n_)
    Xa, (Xb, Xt) = add_te(A.iloc[a], y[a], [A.iloc[b], B], te_cols, seed=k)
    m = lgb.LGBMClassifier(**P).fit(Xa, y[a], eval_set=[(Xb, y[b])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
    oof[b] = m.predict_proba(Xb)[:, 1]; pred += m.predict_proba(Xt)[:, 1] / 5
    print(f"gtest20 fold {k}: auc {roc_auc_score(y[b], oof[b]):.6f} iters {m.best_iteration_} {time.time()-T0:.0f}s", flush=True)
os.makedirs("out/arms_s67", exist_ok=True)
np.save("out/arms_s67/gtest20_oof.npy", oof); np.save("out/arms_s67/gtest20_test.npy", pred)
print(f"OOF gtest20: {roc_auc_score(y, oof):.6f} (base 0.836417)", flush=True)
print("GTEST EXIT 0")
