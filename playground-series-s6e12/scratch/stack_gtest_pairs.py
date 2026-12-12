"""S6-7 stack check (2026-12-12): does the gtest20 member (out/arms_s67/gtest20_*) lift the LR stack by > 0.0001?
Sets: ours 25 (our arms only) and hedge v2 (128, clean). Same LR (C 1.0) as stack_pub_v9.py; outer seeds 7, 42, 2026."""
import warnings
warnings.simplefilter("ignore", RuntimeWarning)
src = open("scratch/stack_pub_v9.py").read(); exec(src.split("ours = [n for n in ok")[0])
o, t = np.load("out/arms_s67/gtest20_oof.npy"), np.load("out/arms_s67/gtest20_test.npy")
ok["our_gtest20"] = (lg(o), lg(t)); print(f"gtest20 oof auc {roc_auc_score(y, o):.6f}", flush=True)
ours = [n for n in ok if n.startswith("our_") and n != "our_gtest20"]; pub = [n for n in ok if n.startswith("pub_")]; new = [n for n in ok if n.startswith("new_")]
SETS = {"ours25": ours, "hedge_v2": ours + [n for n in pub if "najiama" not in n] + [n for n in new if n not in NEWBLEND]}
def cv(names, seed):
    X = np.column_stack([ok[n][0] for n in names]).astype(np.float32); X = (X - X.mean(0)) / X.std(0); oof = np.zeros(len(y))
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        oof[b_] = LogisticRegression(C=1.0, max_iter=1000).fit(X[a_], y[a_]).decision_function(X[b_])
    return roc_auc_score(y, oof)
for k, names in SETS.items():
    d = []
    for s in (7, 42, 2026):
        b, a = cv(names, s), cv(names + ["our_gtest20"], s); d.append(a - b)
        print(f"GSTACK {k} ({len(names)}) seed {s}: base {b:.6f} + gtest20 {a:.6f} delta {a-b:+.6f}", flush=True)
    print(f"GSTACK {k} mean delta {np.mean(d):+.6f}", flush=True)
print("GSTACK EXIT 0")
