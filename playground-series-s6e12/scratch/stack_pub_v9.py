"""v9 pool refresh (Paca S6-5, 2026-12-11): stack_pub.py + public sources newer than 2026-12-03. Decision 3 / S6E12 v4 candidate: the LR stack on logits over our 18+ arms PLUS the public OOF pool (credited:
najiama blends, yekenot RealMLP, monya1 members, jinusun CatBoost value-token, georgymamarin pairs, asteriospanoras bank,
chovyxu GraphSAGE). Every public OOF is checked: length = train rows, AUC on our labels printed (a wrong row order reads ~0.5).
Wins if the LR stack CV beats ours alone (0.836910) by more than noise (~0.0001). Writes out/stack_pub_{oof,test}.npy."""
import glob, os
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
y = (tr.attrition == "Yes").astype(int).to_numpy(); P = "data/pub/"
def lg(p):
    p = np.asarray(p, float)
    if p.min() < 0 or p.max() > 1: return p                      # already a logit / raw score: keep it
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def rk(p): return norm.ppf(rankdata(p) / (len(p) + 1))          # rank -> z (for rank-normalised files)
M = {}
for n in sorted(os.path.basename(p)[:-8] for p in glob.glob("out/arms/*_oof.npy")):
    if os.path.exists(f"out/arms/{n}_test.npy"): M["our_" + n] = (lg(np.load(f"out/arms/{n}_oof.npy")), lg(np.load(f"out/arms/{n}_test.npy")))
for b in ("01", "02", "03", "04"):
    o = pd.read_csv(f"{P}najiama/oof_blend_{b}.csv").set_index("id").OOF_Pred.reindex(tr.id); t = pd.read_csv(f"{P}najiama/test_blend_{b}.csv").set_index("id").attrition.reindex(te.id)
    M[f"pub_najiama_{b}"] = (rk(o.values), rk(t.values))
o = pd.read_csv(f"{P}yekenot_ps-s6-e12-realmlp-py/oof_preds.csv").set_index("id").attrition.reindex(tr.id); t = pd.read_csv(f"{P}yekenot_ps-s6-e12-realmlp-py/submission.csv").set_index("id").attrition.reindex(te.id)
M["pub_yekenot_realmlp"] = (lg(o.values), lg(t.values))
mo = "data/pub/monya1_s6e12-sparse-stairca/"
for f in sorted(glob.glob(mo + "*_oof.npy")):
    n = os.path.basename(f)[:-8]; M[f"pub_monya1_{n}"] = (lg(np.load(f)), lg(np.load(mo + n + "_test.npy")))
M["pub_jinusun_cbtok_d6"] = (lg(np.load(P + "jinusun/cbtok_d6_oof.npy")), lg(np.load(P + "jinusun/cbtok_d6_test.npy")))
g = P + "georgymamarin_s6e12-lb-0-83733-3-p/"; M["pub_georgy_pairs"] = (lg(np.load(g + "oof.npy")), lg(np.load(g + "test.npy")))
a = P + "asteriospanoras_s6e12-starter-eda-ba/"
for n in ("lgb", "tebin", "linear"): M[f"pub_aster_{n}"] = (lg(np.load(a + f"oof_{n}.npy")), lg(np.load(a + f"test_{n}.npy")))
c = pd.read_csv(P + "chovyxu_two-view-graphsage-f/v2_graphsage_oof.csv.gz").set_index("id").graph_blend.reindex(tr.id)
z = np.load(P + "chovyxu_two-view-graphsage-f/v2_graphsage_fold_test_probabilities.npz"); ct = pd.Series(z["probabilities"].mean(0), index=z["ids"]).reindex(te.id)
M["pub_chovyxu_graphsage"] = (lg(c.values), lg(ct.values))


# ---- v9: new public sources (2026-12-04 .. 2026-12-11). NEWBLEND = weights/stack fitted on full OOF labels (leak-prone). ----
NEWBLEND = set()
def add_new(name, o, t, blend=False):
    M["new_" + name] = (lg(np.asarray(o, float)), lg(np.asarray(t, float)))
    if blend: NEWBLEND.add("new_" + name)
G = P + "georgymamarin_s6e12-oof-55-models/npy/"      # georgymamarin 55 models, one split (apache-2.0); parquet -> npy by scratch/pq_to_npy.py
for f in sorted(glob.glob(G + "oof__*.npy")):
    c = os.path.basename(f)[5:-4]
    if c != "ID" and os.path.exists(G + f"test__{c}.npy"): add_new("georgy_" + c, np.load(f), np.load(G + f"test__{c}.npy"))
for f in sorted(glob.glob(G + "lab_oof__*.npy")):
    c = os.path.basename(f)[9:-4]
    if c != "ID" and os.path.exists(G + f"lab_test__{c}.npy"): add_new("georgylab_" + c, np.load(f), np.load(G + f"lab_test__{c}.npy"))
Z = P + "zhurunda_s6e12-attrition-oof-bank/npy/"       # ZhuRunda OOF bank v2
for f in sorted(glob.glob(Z + "oof_predictions__*.npy")):
    c = os.path.basename(f)[len("oof_predictions__"):-4]; add_new("zhurunda_" + c, np.load(f), np.load(Z + f"test_predictions__{c}.npy"))
N = P + "noir1112_s6e12-attrition-oof-and-test-pr/"     # noir1112 bank
for c in ("lgbm", "catboost", "lgb4_te_glm", "xgb3_te_glm", "logreg_stack"):
    o = pd.read_csv(f"{N}oof_{c}.csv").set_index("id").pred.reindex(tr.id); t = pd.read_csv(f"{N}test_{c}.csv").set_index("id").pred.reindex(te.id)
    add_new("noir_" + c, o.values, t.values, blend=(c == "logreg_stack"))
S = P + "sirrajnish_s6e12-lightgbm-oof-and-test-p/"    # sirrajnish LightGBM pair + weighted blend
o = pd.read_csv(S + "oof_predictions.csv").set_index("id").reindex(tr.id); t = pd.read_csv(S + "test_predictions.csv").set_index("id").reindex(te.id)
for c in ("deep", "shallow", "blend"): add_new("sirr_" + c, o["oof_lgb_" + c if c != "blend" else "oof_blend"].values, t["pred_lgb_" + c if c != "blend" else "pred_blend"].values, blend=(c == "blend"))
K = P + "sanikamal_s6e12-employee-attrition-oof-a/"     # sanikamal 6 logit members + his combined logit
o = pd.read_csv(K + "oof_predictions_v2.csv").set_index("id").reindex(tr.id); t = pd.read_csv(K + "test_logits_v2.csv").set_index("id").reindex(te.id)
for c in [c for c in o.columns if c.startswith("logit_")]: add_new("sanikamal_" + c[6:], o[c].values, t[c].values)
add_new("sanikamal_combined", o["oof_logit"].values, t["test_logit"].values, blend=True)
D = P + "dhananjayk2609_s6e12-attrition-own-membe/"    # dhananjayk2609 own members (not the pool manifest members)
for c in ("xgb_orig", "lgb_orig", "lgb_raw", "glm_value", "glm_spline"): add_new("dhananjay_" + c, np.load(D + f"{c}_oof.npy"), np.load(D + f"{c}_test.npy"))
J = P + "jinusun_s6e12-generative-field-token-oof/"    # jinusun generative field-token transformer, 8 seeds/configs
for f in sorted(glob.glob(J + "gen_tf*_oof.npy")):
    c = os.path.basename(f)[:-8]
    if os.path.exists(J + c + "_test.npy"): add_new("jinusun_" + c, np.load(f), np.load(J + c + "_test.npy"))
add_new("lucifer19_own_dfm_s0", np.load(P + "lucifer19_golden-signal-s6e12-members/own_dfm_s0_oof.npy"), np.load(P + "lucifer19_golden-signal-s6e12-members/own_dfm_s0_test.npy"))
ok = {}
for n, (o, t) in M.items():
    bad = (len(o) != len(y)) or (len(t) != len(te)) or np.isnan(o).any() or np.isnan(t).any()
    auc = np.nan if bad else roc_auc_score(y, o)
    print(f"{n:34s} oof auc {auc:.6f}{'  REJECTED (shape/NaN)' if bad else ''}{'  REJECTED (order?)' if not bad and auc < 0.8 else ''}", flush=True)
    if not bad and auc >= 0.8: ok[n] = (o, t)
def stack(names, C=1.0, want_test=False):
    X = np.column_stack([ok[n][0] for n in names]).astype(np.float32); mu, sd = X.mean(0), X.std(0); X = (X - mu) / sd
    oof = np.zeros(len(y))
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=7).split(X, y):
        oof[b_] = LogisticRegression(C=C, max_iter=1000).fit(X[a_], y[a_]).decision_function(X[b_])
    tp = None
    if want_test:
        Xt = (np.column_stack([ok[n][1] for n in names]).astype(np.float32) - mu) / sd
        tp = LogisticRegression(C=C, max_iter=1000).fit(X, y).decision_function(Xt)
    return roc_auc_score(y, oof), tp
ours = [n for n in ok if n.startswith("our_")]; pub = [n for n in ok if n.startswith("pub_")]; new = [n for n in ok if n.startswith("new_")]
najb = {"pub_najiama_01", "pub_najiama_02", "pub_najiama_03", "pub_najiama_04"}
pub_single = [n for n in pub if n not in najb]; v6 = ours + [n for n in pub if n not in ("pub_najiama_04",)]; v8 = ours + pub
new_single = [n for n in new if n not in NEWBLEND]
print(f"counts ours {len(ours)} pub {len(pub)} (singles {len(pub_single)}) new {len(new)} (singles {len(new_single)}, blends {sorted(NEWBLEND)})", flush=True)
sets = {"v6 (ours + pub, najiama 01-03)": v6, "v8 (ours + pub, najiama 01-04)": v8, "v8 + all new": v8 + new,
        "v8 + new singles only": v8 + new_single, "clean: ours + pub singles": ours + pub_single, "clean + new singles": ours + pub_single + new_single}
only = os.environ.get("ONLY")
res = {}
for k_, v_ in sets.items():
    if only and only not in k_: continue
    auc_, _ = stack(v_); res[k_] = auc_; print(f"STACKV9 {k_} ({len(v_)} members): CV {auc_:.6f}", flush=True)
best = max(res, key=res.get) if res else None
if "v8 (ours + pub, najiama 01-04)" in res and best and res[best] > res["v8 (ours + pub, najiama 01-04)"] + 0.0001:
    _, tp = stack(sets[best], want_test=True); np.save("out/stack_pub_v9_test.npy", 1 / (1 + np.exp(-tp)))
    pd.DataFrame({"id": te.id, "attrition": 1 / (1 + np.exp(-tp))}).to_csv("out/sub_v9_candidate.csv", index=False); print("CANDIDATE written from", best)
print("STACKPUBV9 EXIT 0")
