# Evaluating merge predictions

The target is whether a closed PR merged. Maintainer priorities, duplicate submissions and release timing can affect that outcome. Comment quality needs separate evaluation.

## Baseline experiment

The [dataset](data.md) has 1,114 PRs without an AI authorship flag. The oldest 80% within each repository formed the training sample (643 merges in 890 PRs). The remaining 224 included 184 merges and 40 closures without a merge. With this imbalance, a model can achieve 82.1% accuracy while missing every unmerged PR.

| Predictor on the original split | Correct | Detected unmerged | Macro-F1 |
| --- | ---: | ---: | ---: |
| Always predict merge | 184/224 | 0/40 | 0.451 |
| Plain V1 forest | 184/224 | 10/40 | 0.615 |
| Balanced V1 forest in the API | 172/224 | 17/40 | 0.626 |

The balanced model falsely predicted closure for 29 merged PRs, compared with 10 for the plain forest. The original [12-model comparison](../results/tables/exp2_metrics.csv) also includes SVMs, a deliberately leaky V0 variant with review signals and a V2 variant with author history.

## Follow-up timing check

The original split ordered PRs by opening date. In 192 of 890 training rows, the outcome was still unknown when the first test PR in that project opened. Original V2 also used final outcomes of earlier PRs that were still open. Restricting history to earlier closures changed counts for 523 rows, including 111 test rows. The merge rate changed or became unavailable in 351 rows.

The [follow-up script](../src/ml/temporal_validation.py) retains the same 224 holdout IDs and fits a separate pooled model for each project's test interval. For each interval it filters the original 890 training candidates across **all five projects** to PRs opened and closed strictly before the first test opening in that project. This leaves 209 to 821 training examples per fit. It never trains on held-out rows.

For V2, same-author, same-project history updates at each PR opening and can include earlier test PRs whose outcomes are already known. Ties, missing closure times and missing outcomes are excluded. Cold starts have zero prior PRs and an unknown rate, imputed inside the training pipeline. V1 uses no author history.

Three expanding validation folds group equal opening timestamps and exclude training outcomes unresolved at each validation cutoff. The search compares 100 and 300 trees at depth 5 or unlimited depth, using mean ROC AUC and seed 42. Preprocessing is fitted within each fold.

| Refit model | Correct | Accuracy | Detected unmerged | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| V1 plain | 184/224 | 82.1% | 12/40 | 0.635 |
| V1 balanced | 162/224 | 72.3% | 23/40 | 0.622 |
| V2 plain | 191/224 | 85.3% | 11/40 | 0.658 |
| V2 balanced | 189/224 | 84.4% | 17/40 | 0.700 |

The [machine-readable results](../results/tables/temporal_validation.json) include project cutoffs, fold sizes and confusion matrices. Training size, validation and search settings all changed. The differences cannot be attributed to timing alone. The PR snapshots can include later revisions to text, commits and code. This is a retrospective check with known label times. Prospective accuracy at PR opening remains unknown. The fitted follow-up models are discarded.

## What the extension can see

The extension sends the unstaged diff and mode. The API can also accept title, description, commit messages and repository. When metadata is missing it uses empty text and assumes one commit. Holding code and structural features fixed and substituting just these defaults changed 67 of 224 classifications for the original balanced model. Accuracy fell to 159/224 (71.0%). An unstaged diff can differ substantially from a complete PR, so this isolates sensitivity to metadata only.

## LLM results

**Experiment 3** used 16 of the same holdout PRs, including just two that did not merge. The [512 rows](../results/tables/exp3_raw.jsonl) cover 16 prompt/context pairs for each of two tasks. Few-shot with commit messages and role-based prompting with metadata each matched the plain V1 forest at 15/16 and 0.816 macro-F1. Balanced V1 scored 12/16 and 0.590. Pooling all 256 predictions gives 0.525 macro-F1. Only five PRs had human references for comment overlap. [Scored results](../results/tables/exp3_metrics.json)

**Experiment 4** used AI-flagged PRs. One of 25 possible prompt/context pairs (multi-turn with diff alone) is undefined, leaving 24 per task. The [baseline scoring](../results/tables/exp4_metrics.json) includes 76 predictions and 72 comment outputs. Three PRs are complete (two merged, one unmerged). Four additional predictions belong to a fourth PR.

The [matched analysis](../results/tables/exp4_complete.json) excludes the partial PR. Self-reflection identified the same unmerged PR in 3/5 contexts and multi-turn in 2/4. Multi-turn across contexts scored 0.486 macro-F1 over 12 predictions. Repository context across prompts scored 0.498 over 15. Their exact pairing scored **0.250 over three predictions**. No complete PR had a human comment reference. Repeated observations of one PR provide limited evidence.

Issue text was not fetched for this run. The linked-issue context therefore held only a placeholder, and the complete context had no issue text. A free-tier daily token cap ended the run early.

Both grids used Groq. The two-turn repository-context review in the API is a design choice. The experiments establish neither its superiority for comments nor its performance on Qwen.

## Reproduce offline

Use the [locked environment](../README.md#run-locally) from the repository root. The scoring commands regenerate files in `results/`, including figures. Run in a disposable checkout.

```bash
python -m src.ml.temporal_validation
python -m src.llm.score_exp3
python -m src.llm.score_exp4
```

The first command runs the timing check and compares the supplied models on the Experiment 3 subset. The scorers read committed JSONL. Experiment 4 writes both the baseline pooled metrics and `exp4_complete.json`. No provider key is needed. Refitted models can differ slightly between platforms, so the V1 rows of the timing check may not match the published table exactly.

To reproduce the original models, run the following **only in a disposable copy**. These commands replace feature files, models and result tables. The historical option deliberately restores the original V2 timing rule. The original training scripts use shuffled stratified validation.

```bash
python -m src.features.ast_cfg
python -m src.features.feature_extraction --historical
python -m src.ml.train_svm
python -m src.ml.train_rf
python -m src.ml.evaluate
```

Without `--historical` the feature builder writes the corrected V2 to `features_v2_temporal.parquet` and a separate summary. The timing check recomputes its own features from processed inputs.

The local response cache is excluded from Git. `--cache-only` on a grid runner skips misses and makes no live calls. It cannot reconstruct an absent cache. Fresh inference is a separate experiment. Choose a supported provider and model, set a new `--output-path` and budget for provider charges. Grid runners save prompts and responses locally. The API cache setting does not disable grid caching.
