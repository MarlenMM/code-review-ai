"""Retrospective timing check. Never overwrites the baseline models or metrics."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline

from src.api.diff_parsing import parse_unified_diff
from src.api.ml_features import compute_v1_features
from src.features.feature_extraction import T_COLUMNS, assemble_feature_tables
from src.ml.common import (
    DATA_DIR, MODELS_DIR, RANDOM_STATE, TABLES_DIR, VARIANT_COLUMNS,
    build_preprocessor, load_variant, split_by_repo_time,
)


def known_before(rows, cutoff):
    """Across all projects, require both timestamps to precede the cutoff."""
    return rows[(rows.created_at < cutoff) & (rows.closed_at < cutoff)]


def forward_folds(rows):
    """Split distinct opening instants together and purge unresolved labels."""
    times = rows.created_at.drop_duplicates().sort_values().to_numpy()
    for _, validation in TimeSeriesSplit(n_splits=3).split(times):
        train = known_before(rows, times[validation[0]])
        valid = rows[rows.created_at.isin(times[validation])]
        if train.y.nunique() != 2 or valid.y.nunique() != 2:
            raise ValueError("ROC AUC requires both outcomes in each fold")
        yield rows.index.get_indexer(train.index), rows.index.get_indexer(valid.index)


def metrics(y, predictions):
    cm = confusion_matrix(y, predictions, labels=[0, 1])
    return {
        "n": len(y), "correct": int(cm.trace()),
        "accuracy": round(float(cm.trace() / len(y)), 4),
        "not_merged_detected": int(cm[0, 0]), "not_merged": int(cm[0].sum()),
        "macro_f1": round(float(f1_score(y, predictions, average="macro")), 4),
        "confusion_matrix_close_merge": cm.tolist(),
    }


def baseline(test):
    """Compare the baseline forests on identical rows and on the Exp 3 subset."""
    ids = pd.read_json(TABLES_DIR / "exp3_raw.jsonl", lines=True).pr_id.unique()
    sample = test.pr_id.isin(ids)
    if sample.sum() != len(ids):
        raise ValueError("Exp 3 includes rows outside the baseline test set")
    output = {"always_merge": metrics(test.y, np.ones(len(test)))}
    x = test[VARIANT_COLUMNS["v1"]].copy()
    models, predictions = {}, {}
    for mode in ("plain", "balanced"):
        model = joblib.load(MODELS_DIR / f"rf_v1_{mode}.joblib")
        models[mode] = model
        predictions[mode] = model.predict(x)
        output[mode] = metrics(test.y, predictions[mode])
        output[f"{mode}_exp3_subset"] = metrics(test.y[sample], predictions[mode][sample])

    # Only change missing metadata. Hold the measured code features fixed.
    defaults = compute_v1_features(parse_unified_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"))
    for column in [*T_COLUMNS, "m_num_commits"]:
        x[column] = defaults[column]
    masked = models["balanced"].predict(x)
    output["balanced_default_metadata"] = {
        **metrics(test.y, masked), "decisions_changed": int((masked != predictions["balanced"]).sum()),
    }
    return output


def evaluate():
    tables = assemble_feature_tables()
    frame = tables["v1"].merge(
        tables["v2"][["pr_id", "author_prior_merge_rate", "author_prior_pr_count"]],
        on="pr_id", validate="one_to_one",
    )
    prs = pd.read_parquet(DATA_DIR / "pull_requests.parquet").set_index("id")
    frame["closed_at"] = pd.to_datetime(frame.pr_id.map(prs.closed_at), utc=True)
    train, test, _ = split_by_repo_time(frame)
    original = load_variant("v2").set_index("pr_id").loc[frame.pr_id]
    affected = frame.author_prior_pr_count != original.author_prior_pr_count.to_numpy()
    changed = ~np.isclose(frame.author_prior_merge_rate, original.author_prior_merge_rate, equal_nan=True)
    cutoffs = test.groupby("repo").created_at.min()
    output = {
        "baseline": baseline(test),
        "timing": {
            "train_unresolved_at_own_repo_cutoff": int((train.closed_at >= train.repo.map(cutoffs)).sum()),
            "history_counts_changed": int(affected.sum()),
            "test_history_counts_changed": int(frame.loc[affected, "pr_id"].isin(test.pr_id).sum()),
            "history_rates_changed_including_missing": int(changed.sum()),
        },
        "projects": {},
    }
    predictions = pd.DataFrame(index=test.index)
    for repo, block in test.groupby("repo"):
        cutoff = block.created_at.min()
        eligible = known_before(train, cutoff)
        folds = list(forward_folds(eligible))
        report = output["projects"][repo] = {
            "cutoff": cutoff.isoformat(), "train": len(eligible), "test": len(block),
            "latest_training_close": eligible.closed_at.max().isoformat(),
            "fold_sizes_train_validation": [[len(a), len(b)] for a, b in folds],
            "selected": {},
        }
        for variant in ("v1", "v2"):
            columns = VARIANT_COLUMNS[variant]
            for weight in (None, "balanced"):
                name = f"rf_{variant}_{weight or 'plain'}"
                pipeline = make_pipeline(
                    build_preprocessor(columns),
                    RandomForestClassifier(class_weight=weight, random_state=RANDOM_STATE),
                )
                search = GridSearchCV(
                    pipeline,
                    {"randomforestclassifier__n_estimators": [100, 300],
                     "randomforestclassifier__max_depth": [5, None]},
                    scoring="roc_auc", cv=folds, n_jobs=4, error_score="raise",
                )
                search.fit(eligible[columns], eligible.y)
                report["selected"][name] = search.best_params_
                predictions.loc[block.index, name] = search.predict(block[columns])
        print(repo, len(eligible), len(block), flush=True)

    if predictions.isna().any().any():
        raise ValueError("Missing prediction")
    output["temporal"] = {key: metrics(test.y, predictions[key]) for key in predictions}
    return output


if __name__ == "__main__":
    result = evaluate()
    (TABLES_DIR / "temporal_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["temporal"], indent=2))
