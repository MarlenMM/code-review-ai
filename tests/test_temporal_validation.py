"""Cutoffs must hold across repositories and tied opening times."""

import numpy as np
import pandas as pd

from src.ml.temporal_validation import forward_folds, known_before, metrics


def test_training_requires_both_dates_before_cutoff():
    rows = pd.DataFrame({
        "created_at": [1, 1, 1, 1, 3], "closed_at": [2, 3, 4, None, 2],
        "repo": ["a", "a", "b", "b", "b"],
    })
    assert known_before(rows, 3).index.tolist() == [0]


def test_forward_folds_purge_unresolved_rows_and_keep_ties_together():
    rows = pd.DataFrame({
        "created_at": np.repeat(range(20), 2), "closed_at": np.repeat(range(1, 21), 2),
        "repo": ["a", "b"] * 20, "y": [1, 0] * 20,
    }).sample(frac=1, random_state=42)
    folds = list(forward_folds(rows))
    assert len(folds) == 3
    for train, valid in folds:
        cutoff = rows.iloc[valid].created_at.min()
        assert rows.iloc[train].closed_at.max() < cutoff
        assert len(train) == 2 * (cutoff - 1)
        assert len(valid) == 10


def test_metrics_keep_close_as_the_minority_class():
    report = metrics([0, 0, 1], [1, 0, 1])
    assert report["not_merged"] == 2
    assert report["not_merged_detected"] == 1
    assert report["correct"] == 2


def test_metadata_sensitivity_compares_against_full_predictions():
    from src.ml.common import load_variant, split_by_repo_time
    from src.ml.temporal_validation import baseline

    _, test, _ = split_by_repo_time(load_variant("v1"))
    result = baseline(test)
    assert result["balanced"]["correct"] == 172
    assert result["balanced_default_metadata"]["correct"] == 159
    assert result["balanced_default_metadata"]["decisions_changed"] == 67
