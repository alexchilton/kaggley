"""S6-6 disagree-features (2026-12-12): malyshevdanil's risk-conditional stacker on our pools.
Arm: + per-expert disagreement (expert z-logit minus the mean of 8 experts), standardised, times 4 piecewise-linear
risk-band ramps of the consensus (bands (-2,-.75),(-.75,0),(0,.75),(.75,2); scale 0.08, as in his notebook) = 32 extra columns.
Experts fixed before measuring = our-pool analogs of his 8: glm_boost (georgylab), staircase GLM, monya xgb_d2_multite_fe,
jinusun CatBoost tokens, chovyxu GraphSAGE, georgy pairs, monya token ResMLP, raw-view LightGBM (dhananjay lgb_raw).
Baselines: hedge v2 set (clean + new singles, 128, CV 0.837477 at seed 7) and v9 set (v8 + all new, 135, CV 0.837568).
Same LR (C 1.0, lbfgs, max_iter 1000, float32 standardised logits); outer StratifiedKFold seeds 7, 42, 2026.
WIN = arm CV >= base CV + 0.0001 on all 3 seeds. Writes out/sub_disagree_<set>.csv only for a winning set."""
import sys, time, warnings
warnings.simplefilter("ignore", RuntimeWarning)       # macOS Accelerate matmul warnings, also in the baseline logs
src = open("scratch/stack_pub_v9.py").read(); exec(src.split("ours = [n for n in ok")[0])
T0 = time.time()
ours = [n for n in ok if n.startswith("our_")]; pub = [n for n in ok if n.startswith("pub_")]; new = [n for n in ok if n.startswith("new_")]
SETS = {"hedge_v2": ours + [n for n in pub if "najiama" not in n] + [n for n in new if n not in NEWBLEND],
        "v9": ours + pub + new}
EXPERTS = ["new_georgylab_glm_boost", "pub_monya1_glm_staircase", "pub_monya1_xgb_d2_multite_fe", "pub_jinusun_cbtok_d6",
           "pub_chovyxu_graphsage", "pub_georgy_pairs", "pub_monya1_nn_token_resmlp", "new_dhananjay_lgb_raw"]
BANDS = [(-2, -0.75), (-0.75, 0), (0, 0.75), (0.75, 2)]
SEEDS = [7, 42, 2026]
for k, v in SETS.items():
    print(f"set {k}: {len(v)} members; experts present {[e in v for e in EXPERTS]}", flush=True)
    assert all(e in v for e in EXPERTS)
def design(names, arm):
    X = np.column_stack([ok[n][0] for n in names]).astype(np.float32); Xt = np.column_stack([ok[n][1] for n in names]).astype(np.float32)
    mu, sd = X.mean(0), X.std(0); X = (X - mu) / sd; Xt = (Xt - mu) / sd
    if arm:
        idx = [names.index(e) for e in EXPERTS]
        cons, cons_t = X[:, idx].mean(1), Xt[:, idx].mean(1); ex, ext = [], []
        for i in idx:
            d, dt = X[:, i] - cons, Xt[:, i] - cons_t; s = max(d.std(), 0.01); d, dt = d / s, dt / s
            for lo, hi in BANDS:
                ex.append(d * np.clip((cons - lo) / (hi - lo), 0, 1) * 0.08); ext.append(dt * np.clip((cons_t - lo) / (hi - lo), 0, 1) * 0.08)
        X = np.column_stack([X] + ex).astype(np.float32); Xt = np.column_stack([Xt] + ext).astype(np.float32)
    return X, Xt
def cv(X, seed):
    oof = np.zeros(len(y))
    for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        oof[b_] = LogisticRegression(C=1.0, max_iter=1000).fit(X[a_], y[a_]).decision_function(X[b_])
    return roc_auc_score(y, oof)
only = sys.argv[1:] or list(SETS)
for k in only:
    names = SETS[k]; res = {}
    for arm in (False, True):
        X, Xt = design(names, arm)
        for s in SEEDS:
            res[arm, s] = cv(X, s); print(f"DISAGREE {k} {'arm ' if arm else 'base'} seed {s}: CV {res[arm, s]:.6f} cols {X.shape[1]} {time.time()-T0:.0f}s", flush=True)
    d = [res[True, s] - res[False, s] for s in SEEDS]
    win = all(x >= 0.0001 for x in d)
    print(f"DISAGREE {k} deltas {[round(x, 6) for x in d]} mean {np.mean(d):+.6f} -> {'WIN' if win else 'NULL'}", flush=True)
    if win:
        X, Xt = design(names, True); tp = LogisticRegression(C=1.0, max_iter=1000).fit(X, y).decision_function(Xt); p = 1 / (1 + np.exp(-tp))
        pd.DataFrame({"id": te.id, "attrition": p}).to_csv(f"out/sub_disagree_{k}.csv", index=False)
        print(f"wrote out/sub_disagree_{k}.csv nan {np.isnan(p).sum()} range {p.min():.4f}-{p.max():.4f}", flush=True)
print("DISAGREE EXIT 0")
