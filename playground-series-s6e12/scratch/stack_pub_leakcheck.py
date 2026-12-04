"""Leak check for v6 (Alex 2026-12-04, after a forum post on target leaks in blends): public members that are themselves
blends/stacks tuned on full OOF labels (najiama blends) give the outer LR stack an optimistic CV. Compare the stack over
ours + public SINGLE models against ours + the full public pool. Reuses scratch/stack_pub.py's loading (exec up to the stacks)."""
src = open("scratch/stack_pub.py").read(); exec(src.split("ours = [n for n in ok")[0])
ours = [n for n in ok if n.startswith("our_")]; pub = [n for n in ok if n.startswith("pub_")]
blends = [n for n in pub if "najiama" in n]
singles = [n for n in pub if n not in blends]
for name, names in [("ours only", ours), ("ours + public singles", ours + singles), ("ours + full public (v6)", ours + pub),
                    ("public singles only", singles), ("najiama blends only", blends)]:
    cv, _, _ = stack(names); print(f"{name:28s} n={len(names):2d}  stack CV {cv:.6f}", flush=True)
print("LEAKCHECK EXIT 0")
