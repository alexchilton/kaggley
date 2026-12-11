"""Read untrusted parquet files with pyarrow (iwb venv, run with -I) and write one float64 .npy per column. Args: src_dir out_dir."""
import sys, os, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
for f in sorted(os.listdir(src)):
    if not f.endswith(".parquet"): continue
    d = pd.read_parquet(os.path.join(src, f)); base = f[:-8]
    for c in d.columns:
        if c in ("id", "fold"): continue
        np.save(os.path.join(out, f"{base}__{c}.npy"), d[c].to_numpy(float))
    if "id" in d.columns: np.save(os.path.join(out, f"{base}__ID.npy"), d["id"].to_numpy())
    print(f, d.shape, flush=True)
