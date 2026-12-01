"""Token network member (monya1 idea, our own build): a third model family for the LR stack.

Every column becomes tokens: its exact value (or 256-quantile bin), and for floats the integer part and first decimal;
monthly_income also its leading-3-digit chunk; the rule flags as tokens too. Each token gets a learned embedding (dim D);
the column embeddings are concatenated and fed to a 2-block residual MLP. Same 5 folds (seed 42), early stop on fold AUC.
Wins if it lifts the LR stack over 0.836849 (glm stack): it must make errors the trees and the GLM do not.
Saves out/arms/nn_tok_{oof,test}.npy.  Checkpoint per fold: out/arms/nn_tok_fold<k>.npz (--resume skips finished folds).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

D, HID, EPOCHS, BS, LR, WD, PATIENCE = 8, 256, 12, 2048, 2e-3, 1e-5, 2     # tuning numbers
NAME, SEEDS, DROP = "nn_tok", 1, 0.1
for kv in [x for x in sys.argv[1:] if "=" in x]:          # sweep overrides, e.g. LR=5e-4 D=16 SEEDS=3 NAME=nn_tok_b
    k_, v_ = kv.split("="); globals()[k_] = type(globals()[k_])(v_)
T0 = time.time(); dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
y = (tr.attrition == "Yes").astype(int).values
CATS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
NUMS = [c for c in tr.columns if c not in CATS + ["id", "attrition"]]
allv = pd.concat([tr[NUMS + CATS], te[NUMS + CATS]], ignore_index=True)
cols = []
for c in CATS:
    cols.append(pd.factorize(allv[c].astype(str))[0])
for c in NUMS:
    v = allv[c].values.astype(float); u = np.unique(v)
    cols.append(np.searchsorted(u, v) if len(u) <= 256 else np.searchsorted(np.unique(np.quantile(v, np.linspace(0, 1, 257)[1:-1])), v, side="right"))
    if not np.allclose(v, np.round(v)):
        ip = np.floor(v + 1e-9); cols += [pd.factorize(ip)[0], np.round((v - ip) * 10).astype(int)]
inc = allv.monthly_income.astype(int).values; cols.append(pd.factorize(np.where(inc >= 10000, inc // 100 + 100000, inc // 10))[0])
cap = allv.total_working_years - (allv.age - 20); gap = allv.years_at_company - allv.years_since_promotion
cols += [(cap.abs() < 0.05).astype(int).values, (gap.abs() < 0.05).astype(int).values + 2 * (gap < -1e-6).astype(int).values]
K = np.stack(cols, 1).astype(np.int64); card = K.max(0) + 1; off = np.concatenate([[0], np.cumsum(card)[:-1]]); K = K + off
print(f"tokens: {K.shape[1]} columns, vocab {card.sum()}, device {dev}", flush=True)
Ktr, Kte = torch.tensor(K[:len(tr)]), torch.tensor(K[len(tr):])


class Net(nn.Module):
    def __init__(self, vocab, ncol):
        super().__init__()
        self.emb = nn.Embedding(vocab, D); self.lin = nn.Embedding(vocab, 1)       # lin = the GLM part, emb = interactions
        self.inp = nn.Linear(ncol * D, HID)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(HID), nn.Linear(HID, HID), nn.GELU(), nn.Dropout(DROP), nn.Linear(HID, HID)) for _ in range(2)])
        self.out = nn.Linear(HID, 1)
        nn.init.zeros_(self.lin.weight); nn.init.normal_(self.emb.weight, std=0.01)

    def forward(self, k):
        h = self.inp(self.emb(k).flatten(1))
        for b in self.blocks: h = h + b(h)
        return self.out(h).squeeze(1) + self.lin(k).sum(1).squeeze(1)


def predict(m, X):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 16384): out.append(m(X[i:i + 16384].to(dev)).float().cpu())
    return torch.cat(out).numpy()


resume = "--resume" in sys.argv
oof, pred = np.zeros(len(tr)), np.zeros(len(te))
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)):
    ck = Path(f"out/arms/{NAME}_fold{k}.npz")
    if resume and ck.exists():
        z = np.load(ck); oof[b], pred = z["oof"], pred + z["test"] / 5; print(f"fold {k}: restored from {ck} (auc {roc_auc_score(y[b], oof[b]):.6f})", flush=True); continue
    so, st = np.zeros(len(b)), np.zeros(len(te))
    for sd in range(SEEDS):
      torch.manual_seed(k * 100 + sd); m = Net(int(card.sum()), K.shape[1]).to(dev)
      opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
      Xa, ya, Xb = Ktr[a], torch.tensor(y[a], dtype=torch.float32), Ktr[b]; best, bad, bo, bt = -1, 0, None, None
      for ep in range(EPOCHS):
          m.train(); perm = torch.randperm(len(Xa))
          for i in range(0, len(Xa), BS):
              idx = perm[i:i + BS]; opt.zero_grad()
              loss = nn.functional.binary_cross_entropy_with_logits(m(Xa[idx].to(dev)), ya[idx].to(dev)); loss.backward(); opt.step()
          sched.step(); pb = predict(m, Xb); s = roc_auc_score(y[b], pb)
          print(f"fold {k} epoch {ep}: auc {s:.6f} {time.time()-T0:.0f}s", flush=True)
          if s > best: best, bad, bo, bt = s, 0, pb, predict(m, Kte)
          else:
              bad += 1
              if bad >= PATIENCE: break
      so += bo / SEEDS; st += bt / SEEDS
    oof[b] = so; pred += st / 5; np.savez(ck, oof=so, test=st)
    print(f"fold {k}: best {best:.6f}", flush=True)
sig = lambda z: 1 / (1 + np.exp(-z))
np.save(f"out/arms/{NAME}_oof.npy", sig(oof)); np.save(f"out/arms/{NAME}_test.npy", sig(pred))
print(f"OOF {NAME}: {roc_auc_score(y, oof):.6f}", flush=True)
print("NN EXIT")
