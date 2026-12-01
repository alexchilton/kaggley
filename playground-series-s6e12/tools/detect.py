"""Read a Playground competition from its files and pages: target, id, task type, submission format, metric, original dataset.

    python detect.py <data_dir> [--slug SLUG] [--pages pages.csv]     # prints the config as JSON

Nothing here joins, downloads or submits. `fetch_pages` runs `kaggle competitions pages list`, which works before joining.
"""
import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

KAGGLE = str(Path.home() / "Library/Python/3.12/bin/kaggle")
csv.field_size_limit(10**8)

# ---- pages -------------------------------------------------------------------------------------------------------


def parse_pages_csv(text):
    """`kaggle competitions pages list --content --csv` output -> {page name: content}. The CLI prints an upgrade warning on stdout first."""
    lines = text.splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if l.startswith("name,content")), None)
    if start is None:
        return {}
    return {r["name"]: r["content"] for r in csv.DictReader(io.StringIO("".join(lines[start:])))}


def fetch_pages(slug, timeout=120):
    r = subprocess.run([KAGGLE, "competitions", "pages", "list", "--content", "--csv", slug],
                       capture_output=True, text=True, timeout=timeout)
    return parse_pages_csv(r.stdout)


def page(pages, prefix):
    return next((v for k, v in pages.items() if k.lower().startswith(prefix)), "")


# ---- metric ------------------------------------------------------------------------------------------------------
# Most specific first: "root mean squared logarithmic error" must not match the plain RMSE rule.
METRIC_RULES = [
    ("rmsle", r"root mean squared? log|\bRMSLE\b"),
    ("map@k", r"mean average precision|\bMAP\s*@"),
    ("auc", r"area under the roc|roc[ _-]?auc|\bAUC\b"),
    ("logloss", r"log[ -]?loss|logarithmic loss|cross[- ]entropy"),
    ("balanced_accuracy", r"balanced accuracy"),
    ("qwk", r"quadratic weighted kappa|\bQWK\b"),
    ("mcc", r"matthews"),
    ("f1_macro", r"macro[- ]?(averaged )?f1|f1[- ]?macro|macro[- ]averaged f"),
    ("f1", r"\bF1\b|f-?score"),
    ("mape", r"mean absolute percentage|\bMAPE\b"),
    ("rmse", r"root mean squared? error|\bRMSE\b"),
    ("mae", r"mean absolute error|\bMAE\b"),
    ("r2", r"\bR2\b|R\^2|r-squared|coefficient of determination"),
    ("accuracy", r"accuracy"),
]
FALLBACK = {"binary": "auc", "regression": "rmse"}   # multiclass depends on the submission format, see default_metric


def parse_metric(eval_text):
    """First rule that matches the evaluation page wins. Returns (metric, matched text) or (None, None)."""
    t = re.sub(r"\s+", " ", eval_text or "")
    # the page template opens with a boilerplate paragraph; the real text follows the '---'
    for name, pat in METRIC_RULES:
        m = re.search(pat, t, re.I)
        if m:
            if name == "rmse" and re.search(r"logarithm", t, re.I):
                name = "rmsle"          # "RMSE between the logarithm of the predicted and observed" is RMSLE in practice
            lo = max(0, m.start() - 60)
            return name, t[lo:m.end() + 60].strip()
    return None, None


def topk_from_text(eval_text):
    m = re.search(r"MAP\s*@\s*(\d+)", eval_text or "", re.I)
    return int(m.group(1)) if m else None


def default_metric(task, sub_format):
    if task == "multiclass":
        return {"probcols": "logloss", "topk": "map@k"}.get(sub_format, "accuracy")
    if task == "binary" and sub_format == "label":
        return "accuracy"
    return FALLBACK[task]


# ---- schema ------------------------------------------------------------------------------------------------------


def find_files(data_dir):
    """Find train/test/sample_submission under data_dir (rglob, the Kaggle mount path varies). Prefer the folder that has all three."""
    data_dir = Path(data_dir)
    for tr in sorted(data_dir.rglob("train.csv"), key=lambda p: len(p.parts)):
        d = tr.parent
        subs = sorted(d.glob("sample_submission*.csv"))
        if (d / "test.csv").exists() and subs:
            return tr, d / "test.csv", subs[0]
    raise FileNotFoundError(f"no folder under {data_dir} holds train.csv, test.csv and sample_submission*.csv")


POSITIVE_WORDS = ["1", "1.0", "true", "yes", "y", "positive", "pos", "present", "high", "fraud", "default", "churn"]


def detect_schema(data_dir, nrows=200_000):
    train_p, test_p, sub_p = find_files(data_dir)
    tr_head = pd.read_csv(train_p, nrows=5)
    te_head = pd.read_csv(test_p, nrows=5)
    sub = pd.read_csv(sub_p, nrows=2000)
    id_col = sub.columns[0]
    sub_targets = list(sub.columns[1:])
    only_train = [c for c in tr_head.columns if c not in te_head.columns]
    notes = []
    if len(sub_targets) == 1 and sub_targets[0] in tr_head.columns:
        target = sub_targets[0]
    elif len(only_train) == 1:
        target = only_train[0]
    else:
        raise ValueError(f"cannot pick the target: train-only columns {only_train}, submission columns {sub_targets}")
    if only_train != [target]:
        notes.append(f"train-only columns besides the target, dropped: {[c for c in only_train if c != target]}")
    y = pd.read_csv(train_p, usecols=[target], nrows=nrows)[target]
    n_unique = y.nunique()

    sub_format, topk, class_cols = None, None, []
    if len(sub_targets) > 1:
        task, sub_format, class_cols = "multiclass", "probcols", sub_targets
    else:
        sv = sub[sub_targets[0]]
        numeric_y = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
        integer_y = numeric_y and bool((y.dropna() % 1 == 0).all())
        if n_unique == 2:
            task = "binary"
        elif numeric_y and (not integer_y or n_unique > 30):
            task = "regression"
        else:
            task = "multiclass"
        if task == "regression":
            sub_format = "value"
        elif (sv.dtype == object or pd.api.types.is_string_dtype(sv)) and sv.astype(str).str.contains(" ").any():
            sub_format, topk = "topk", int(sv.astype(str).str.split().str.len().max())
        elif task == "binary" and pd.api.types.is_float_dtype(sv):
            sub_format = "prob"          # a float column asks for probabilities, even if the sample only holds 0.0/1.0
        else:
            sub_format = "label"
    pos_label = None
    if task == "binary":
        labels = sorted(y.dropna().unique().tolist(), key=str)
        word = [l for l in labels if str(l).strip().lower() in POSITIVE_WORDS]
        pos_label = word[0] if word else y.value_counts().index[-1]   # else the minority class
        notes.append(f"positive class taken as {pos_label!r} of {labels}")
    return dict(train=str(train_p), test=str(test_p), sample=str(sub_p), id_col=id_col, target=target, task=task,
                sub_format=sub_format, topk=topk, class_cols=class_cols, pos_label=_py(pos_label), n_classes=int(n_unique), notes=notes)


def _py(v):
    return v.item() if hasattr(v, "item") else v


# ---- original dataset hint -----------------------------------------------------------------------------------------


def original_hint(pages, title_words="", search=True, timeout=60):
    """Name the dataset the synthetic data was generated from: links on the data page first, then a Kaggle dataset search."""
    text = page(pages, "data") + "\n" + page(pages, "abstract") + "\n" + page(pages, "overview")
    links = []
    for m in re.finditer(r"\[([^\]]+)\]\((https?://www\.kaggle\.com/datasets/[^)\s]+)\)", text):
        links.append({"name": re.sub(r"\s+", " ", m.group(1)).strip(), "url": m.group(2), "source": "data page link"})
    for m in re.finditer(r"(?<!\()https?://(?:www\.)?(?:kaggle\.com/datasets|archive\.ics\.uci\.edu)/[^\s)\]]+", text):
        if not any(l["url"] == m.group(0) for l in links):
            links.append({"name": m.group(0).rsplit("/", 1)[-1], "url": m.group(0), "source": "data page url"})
    sentence = ""
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", re.sub(r"\s+", " ", text))
    m = re.search(r"[^.]*(generated from|inspired by|based on)[^.]*\.", plain, re.I)
    if m:
        sentence = m.group(0).strip()
    found = []
    if search and title_words:
        try:
            r = subprocess.run([KAGGLE, "datasets", "list", "-s", title_words, "--sort-by", "votes", "--csv"],
                               capture_output=True, text=True, timeout=timeout)
            lines = [l for l in r.stdout.splitlines() if not l.startswith("Warning:")]
            for row in list(csv.DictReader(io.StringIO("\n".join(lines))))[:5]:
                found.append({"name": row.get("title", ""), "url": "https://www.kaggle.com/datasets/" + row.get("ref", ""),
                              "source": f"kaggle datasets list -s '{title_words}'"})
        except Exception as e:  # a hint only: never fail the build on it
            found.append({"name": f"search failed: {e}", "url": "", "source": "kaggle datasets list"})
    return {"sentence": sentence, "candidates": links + found}


def goal_text(pages):
    a = page(pages, "abstract")
    m = re.search(r"\*\*Your Goal:\*\*\s*(.+)", a)
    return m.group(1).strip() if m else ""


def search_words(goal):
    """'Predicting credit card fraud.' -> 'credit card fraud'"""
    g = re.sub(r"[^\w\s-]", " ", goal).lower()
    g = re.sub(r"^\s*(your goal is to )?(predict(ing)?|classify(ing)?|forecast(ing)?|estimat(e|ing))\s+(the\s+)?", "", g)
    words = [w for w in g.split() if w not in {"the", "a", "an", "of", "whether", "which", "for", "and", "to", "will", "based", "on"}]
    return " ".join(words[:4])


# ---- everything --------------------------------------------------------------------------------------------------


def detect(data_dir, slug=None, pages=None, search=True):
    cfg = detect_schema(data_dir)
    cfg["slug"] = slug or Path(data_dir).name
    if pages is None:
        pages = fetch_pages(cfg["slug"]) if slug else {}
    ev = page(pages, "evaluation")
    metric, why = parse_metric(ev)
    if metric:
        cfg["metric_source"] = f'evaluation page: "...{why}..."'
    else:
        metric = default_metric(cfg["task"], cfg["sub_format"])
        cfg["metric_source"] = ("ASSUMED from the task type (" + cfg["task"] + ", submission format " + cfg["sub_format"] +
                                "): the evaluation page was " + ("empty or unreadable" if not ev else "not matched by any rule"))
    if metric == "map@k":
        cfg["topk"] = cfg["topk"] or topk_from_text(ev) or 3
    if cfg["task"] == "regression" and metric in ("auc", "logloss", "accuracy", "balanced_accuracy", "map@k", "f1", "f1_macro", "mcc"):
        cfg["notes"].append(f"metric {metric} contradicts a regression target; kept the page's metric, check it")
    cfg["metric"] = metric
    cfg["goal"] = goal_text(pages)
    cfg["data_description"] = page(pages, "data")[:3000]
    cfg["evaluation_text"] = ev[:3000]
    cfg["original"] = original_hint(pages, search_words(cfg["goal"]), search=search)
    return cfg


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--slug")
    ap.add_argument("--pages", help="saved pages csv instead of calling the CLI")
    ap.add_argument("--no-search", action="store_true")
    a = ap.parse_args()
    pg = parse_pages_csv(Path(a.pages).read_text()) if a.pages else None
    print(json.dumps(detect(a.data_dir, a.slug, pg, search=not a.no_search), indent=2, default=str))
