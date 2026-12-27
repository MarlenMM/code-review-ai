"""Load the baseline balanced V1 forest. Its score is uncalibrated.

On the baseline holdout, weighting raised recall for PRs that did not
merge from 10/40 to 17/40 and reduced accuracy from 184/224 to 172/224.
V1 needs no author history. See docs/evaluation.md for timing limitations.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.features.feature_extraction import V1_FEATURE_COLUMNS

MODEL_PATH = Path("results/models/rf_v1_balanced.joblib")
MODEL_NAME = "rf_v1_balanced"


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} not found -- run `python -m src.ml.train_rf` first."
        )
    return joblib.load(MODEL_PATH)


def predict_merge_probability(features: dict[str, float]) -> float:
    """P(merged), i.e. `predict_proba`'s column for class `1` -- looked up by
    `model.classes_` rather than assumed to be index 1, since a saved
    `Pipeline`'s class ordering is a property of the fitted estimator, not
    something this caller should hard-code."""
    model = load_model()
    row = pd.DataFrame([{col: features[col] for col in V1_FEATURE_COLUMNS}])
    proba = model.predict_proba(row)[0]
    classes = list(model.classes_)
    return float(proba[classes.index(1)])
