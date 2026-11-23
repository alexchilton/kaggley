"""The metric parser on the real evaluation pages of 27 past Playground episodes.

A wrong metric means a wrong submission format or a blend tuned for the wrong score, with nobody awake to see it.
Expected values are what each episode actually scored (read from the pages by hand, 2026-11-23).
Run: .venv/bin/python -m pytest tests -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import detect  # noqa: E402

FIX = Path(__file__).parent / "fixtures/pages"
EXPECTED = {
    "s4e2": "accuracy", "s4e5": "r2", "s4e10": "auc", "s4e12": "rmsle",
    "s5e1": "mape", "s5e2": "rmse", "s5e3": "auc", "s5e4": "rmse", "s5e5": "rmsle", "s5e6": "map@k", "s5e7": "accuracy",
    "s5e8": "auc", "s5e9": "rmse", "s5e10": "rmse", "s5e11": "auc", "s5e12": "auc",
    "s6e1": "rmse", "s6e2": "auc", "s6e3": "auc", "s6e4": "balanced_accuracy", "s6e5": "auc", "s6e6": "balanced_accuracy",
    "s6e7": "balanced_accuracy", "s6e8": "auc", "s6e9": "auc", "s6e10": "auc", "s6e11": "auc",
}


@pytest.mark.parametrize("ep,want", sorted(EXPECTED.items()))
def test_metric_from_evaluation_page(ep, want):
    pages = detect.parse_pages_csv((FIX / f"playground-series-{ep}.csv").read_text())
    got, _ = detect.parse_metric(detect.page(pages, "evaluation"))
    assert got == want


def test_map_at_3_not_the_formula_typo():
    # s5e6 says "MAP@3" in the text and "MAP@5" in the formula; the submission holds 3 labels
    pages = detect.parse_pages_csv((FIX / "playground-series-s5e6.csv").read_text())
    assert detect.topk_from_text(detect.page(pages, "evaluation")) == 3


def test_original_dataset_named_from_data_page():
    pages = detect.parse_pages_csv((FIX / "playground-series-s6e11.csv").read_text())
    hint = detect.original_hint(pages, search=False)
    assert hint["candidates"][0]["url"] == "https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026"
