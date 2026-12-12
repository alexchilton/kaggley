"""Hedge v2 (S6-9, 2026-12-12): LR stack over our 25 arms + public SINGLE models, old and new (no blend-tuned members:
najiama 01-04, noir logreg_stack, sirrajnish blend, sanikamal combined). The 'clean + new singles' set of stack_pub_v9.py
(CV 0.837477 on 2026-12-11). Writes out/sub_hedge_v2.csv. Reuses stack_pub_v9.py's loading (exec up to the stacks)."""
src = open("scratch/stack_pub_v9.py").read(); exec(src.split("ours = [n for n in ok")[0])
ours = [n for n in ok if n.startswith("our_")]; pub = [n for n in ok if n.startswith("pub_")]; new = [n for n in ok if n.startswith("new_")]
names = ours + [n for n in pub if "najiama" not in n] + [n for n in new if n not in NEWBLEND]
assert not any(n in NEWBLEND or "najiama" in n for n in names)
cv, tp = stack(names, want_test=True); p = 1 / (1 + np.exp(-tp))
print(f"HEDGE2 n={len(names)} stack CV {cv:.6f}; test nan {np.isnan(p).sum()} range {p.min():.4f}-{p.max():.4f}", flush=True)
pd.DataFrame({"id": te.id, "attrition": p}).to_csv("out/sub_hedge_v2.csv", index=False)
print("HEDGE2 EXIT 0")
