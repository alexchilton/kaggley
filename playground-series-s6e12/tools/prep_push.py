"""Make the kernel notebook ready to push: section 5 (works / fails table) current, no local paths, no local outputs.

    python tools/prep_push.py

Kaggle re-runs the notebook, so local outputs are dropped (they carry local paths).
The config cell gets the same public_cfg scrub the generator now applies (playground-next/make_nb.py).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "playground-next"))
from make_nb import public_cfg  # noqa: E402

P = Path(__file__).resolve().parents[1] / "kernel/s6e12-employee-attrition-eda-gbdt-blend.ipynb"

SECTION5 = """## 5. What worked, what did not, what next

| Version | Change | OOF AUC | Public LB |
|---|---|---|---|
| v1 | LightGBM + XGBoost + CatBoost, default settings, grid blend | 0.836025 | 0.83727 |
| v2 | + per-value target encoding with 3-leaf LightGBM, + CatBoost with every column categorical, hill-climb rank blend | 0.836678 | pending |

**Worked:** the two v2 members.
3-leaf LightGBM on per-value target encodings scores 0.836441 alone, CatBoost with every column categorical 0.836298; the old best single model was 0.835743.
Their 50/50 rank blend is the whole v2 gain; the three v1 models get zero weight.

**Did not help** (each a change to the 3-leaf TE LightGBM, same 5 folds, base OOF 0.836417 in the test script):

| Idea | Source | OOF AUC | vs base |
|---|---|---|---|
| Append the original dataset (5,000 rows) to every fold | common practice | 0.835278 vs 0.835234 (plain LightGBM) | +0.00004, noise |
| Logistic regression fitted on the original data, as a feature | forum | 0.836370 | -0.00005 |
| Wellbeing composite, burnout x engagement, overtime minus job-role mean | forum | 0.836409 | -0.00001 |
| Monthly income keyed by its leading 3 digits | goodpjw2008 | 0.836477 | +0.00006, noise |
| 2 leaves per tree | ours | 0.835890 | -0.00053 |
| 4 leaves per tree | ours | 0.836441 | +0.00002, noise |

**Next:** a per-value GAM as the trees' start margin (goodpjw2008); more seeds of the two members; a logistic-regression stack on the members' logits instead of the rank hill-climb.

Every number above was computed in this notebook or on the same folds, unless credited.
If it helps you, an upvote is appreciated.
"""

nb = json.loads(P.read_text())
done = []
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "markdown" and s.startswith("## 5. What"):
        c["source"] = SECTION5; done.append("section 5")
    if c["cell_type"] == "code" and "CFG = json.loads(" in s:
        m = re.search(r"CFG = json\.loads\((.*?)\)\n", s)
        cfg = json.loads(eval(m.group(1)))
        c["source"] = s.replace(m.group(0), f"CFG = json.loads({json.dumps(json.dumps(public_cfg(cfg)))})\n"); done.append("config")
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
text = json.dumps(nb)
assert "/Users/" not in text, "a local path is still in the notebook"
assert done == ["config", "section 5"] or sorted(done) == ["config", "section 5"], done
P.write_text(json.dumps(nb, indent=1))
print("ready:", done, len(nb["cells"]), "cells")
