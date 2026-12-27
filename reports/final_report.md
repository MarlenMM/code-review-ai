---
title: "Code Review AI"
subtitle: "Merge Prediction and Assisted Code Review in VS Code"
author: "Marlen Melis"
date: "December 2026"
geometry: margin=0.9in
fontsize: 11pt
colorlinks: true
urlcolor: blue
---

# Executive summary

Code Review AI combines a VS Code extension with a FastAPI service to review unstaged Git diffs. A local Random Forest estimates whether a change resembles pull requests that merged, and an optional two-turn language model generates review comments that anchor back to changed lines in the editor.

A central modeling trade-off is class imbalance. Of 224 held-out pull requests, 184 merged. Always predicting merge achieves 82.1% accuracy while missing all 40 unmerged PRs. The balanced Random Forest served by the API identified 17 of those 40 unmerged PRs (compared with 10 for the plain forest), at the cost of 29 false alarms versus 10.

A follow-up evaluation corrected two temporal-leakage issues in the baseline validation protocol. The shipped extension retains the baseline V1 forest. All research metrics below evaluate historical pull requests with richer metadata than a local working-tree diff supplies.

## 1. Research questions

1. How do class weighting and feature availability affect the detection of PRs that close without merging?
2. How do language model predictions compare on identical PRs, and what evidence is available regarding generated review comments?
3. Which parts of the code-review workflow can run locally on an unstaged Git diff?

## 2. Dataset and AI-signal detection

The dataset covers closed pull requests from five open-source repositories: VS Code, .NET Runtime, ASP.NET Core, Semantic Kernel, and Home Assistant Core. To ensure adequate agent-authored coverage, the sampler targeted up to 100 Copilot coding-agent PRs per project and filled remaining slots with recent closed PRs up to 300 per project. Five requests exhausted the HTTP 502 retry budget and one slot overlapped due to pagination drift, yielding 1,494 distinct PRs.

A layered detector combined GitHub GraphQL actor typing (`Bot` vs. `User`), curated allowlists of AI coding agents and review bots, and secondary commit-trail evidence. The authorship flag captures both agent-opened PRs and human-opened PRs with agent commit trails; unflagged PRs may still involve undetected AI assistance. AI reviewer participation was tracked separately.

| Sample | PRs | Merged | Merge rate |
|:---|---:|---:|---:|
| Flagged for AI authorship or assistance | 380 | 248 | 65.3% |
| Unflagged | 1,114 | 827 | 74.2% |
| All | 1,494 | 1,075 | 72.0% |

The pooled merge-rate difference reverses in two of the five repositories (`dotnet/aspnetcore` and `microsoft/semantic-kernel`). Because the sampling design deliberately enriches for agent PRs and repositories differ substantially, these figures cannot establish causal authorship effects or measure project-wide AI adoption.

A [precision check](https://github.com/MarlenMM/code-review-ai/blob/main/results/tables/exp1_precision_check.md) covered 40 random flagged PRs and all 19 commit-trail cases. The random sample had no false positives. At least two of the 19 cases were false positives and one is unclear. None of the three was used to train, test, or prompt a model. The check measures precision, not recall.

### Feature extraction

The feature pipeline combines modification metrics (additions, deletions, churn, file-status counts, hunk counts), textual lengths and word counts, and structural AST/CFG metrics reconstructed from post-change diff hunks. Python hunks are parsed with `ast` and `staticfg` when syntactically complete; TypeScript, JavaScript, and C# hunks use `tree-sitter` with an AST decision-node CFG approximation. Partial hunk syntax and missing patches limit structural coverage (71.8% of unflagged PRs have parseable code).

The public dataset omits commit author names and email fields and masks email-shaped text and signed URL parameters. Public GitHub logins and PR identifiers remain linkable. Full provenance and reuse terms are documented in the [data notes](https://github.com/MarlenMM/code-review-ai/blob/main/docs/data.md).

## 3. Machine learning merge prediction

The baseline study trained RBF-kernel SVMs and Random Forests with and without balanced class weighting across three feature sets. V0 intentionally includes post-review process signals (approvals, review counts, comment counts, labels) to quantify review-outcome leakage. V1 comprises 28 modification, structural, and textual features. V2 replaces commit count and total commit-message length with per-repository author merge history.

Within each project, the oldest 80% of unflagged PRs by opening time formed the training set (643 merges in 890 PRs) and the newest 20% formed the held-out test set (224 PRs: 184 merged, 40 unmerged). The baseline grid search used 5-fold stratified cross-validation. The table below compares the baseline holdout against a closure-aware forward-validation follow-up on the same 224 PRs.

| Approach | Accuracy | Unmerged detected | Macro-F1 |
|:---|---:|---:|---:|
| Always merge | 82.1% | 0/40 | 0.451 |
| Baseline V1 plain | 82.1% | 10/40 | 0.615 |
| Baseline V1 balanced | 76.8% | 17/40 | 0.626 |
| Follow-up V1 plain | 82.1% | 12/40 | 0.635 |
| Follow-up V1 balanced | 72.3% | 23/40 | 0.622 |
| Follow-up V2 plain | 85.3% | 11/40 | 0.658 |
| Follow-up V2 balanced | 84.4% | 17/40 | 0.700 |

### Temporal validation and interpretation

At the opening timestamp of the first test PR in each repository, 192 of the 890 baseline training PRs were still open (unresolved). Baseline V2 also counted earlier PRs that had not yet closed when a target PR opened. Restricting author history strictly to prior closures altered history counts on 523 rows (including 111 test rows) and changed or nulled prior merge rates on 351 rows. V1 uses no author history.

The follow-up fits a separate pooled model for each project's test window using only training candidates opened and closed strictly before that window begins (209 to 821 eligible examples per fit). Three expanding forward-validation folds enforce the closure cutoff inside cross-validation, and V2 author history updates strictly from earlier closed outcomes.

Because final PR snapshots can still reflect post-opening edits, and training sizes, search grids, and cross-validation all changed together, differences cannot be attributed to timing alone. Prospective accuracy at PR opening time remains unmeasured. Full per-project cutoffs and reproduction commands are in the [evaluation guide](https://github.com/MarlenMM/code-review-ai/blob/main/docs/evaluation.md).

## 4. LLM code review on unflagged PRs

An LLM benchmark grid evaluated 16 unflagged holdout PRs (14 merged, 2 unmerged) across four context tiers and four prompting strategies (zero-shot, few-shot, chain-of-thought, role-based) for both merge prediction and review-comment generation (512 total cells on Groq `llama-3.1-8b-instant`).

| Method | Correct | Macro-F1 |
|:---|---:|---:|
| Plain V1 forest | 15/16 | 0.816 |
| Balanced V1 forest | 12/16 | 0.590 |
| Few-shot with commit messages | 15/16 | 0.816 |
| Role-based with metadata | 15/16 | 0.816 |
| All LLM settings pooled | 217/256 | 0.525 |

The two highest-scoring LLM configurations matched the plain V1 forest at 15/16, while pooled predictions achieved 0.525 macro-F1 (9.4% not-merged recall). Selecting peak settings on a 16-PR, 14:2 skewed subset offers limited generalization evidence. Only five PRs contained human review comments for BLEU/ROUGE scoring, and n-gram overlap is a weak proxy for review usefulness.

## 5. LLM code review on AI-flagged PRs

A second grid evaluated AI-flagged PRs across five software-engineering context tiers (diff, PR description, lightweight repository context, linked issue, and complete SE context) and five strategies (role-based, few-shot, chain-of-thought, two-turn self-reflection, and two-turn progressive context disclosure). Excluding the undefined pairing of multi-turn disclosure with diff-only context left 24 pairs per task. Free-tier quota limits stopped the run at 148 outputs: three complete PRs (48 cells each: 2 merged, 1 unmerged) plus four merge predictions on a fourth PR. The [matched comparison table](https://github.com/MarlenMM/code-review-ai/blob/main/results/tables/exp4_complete.json) excludes the partial PR. Issue text was not fetched for this run. The linked-issue context therefore held only a placeholder, and the complete context had no issue text.

On the three complete PRs, single-shot baseline strategies (role-based, few-shot, chain-of-thought) never detected the unmerged PR (0.0 recall across every tier). Self-reflection identified it in 3 of 5 contexts and multi-turn in 2 of 4 — repeated observations of a single unmerged PR.

Pooled across contexts, multi-turn scored 0.486 macro-F1 over 12 predictions; pooled across strategies, repository context scored 0.498 over 15 predictions. Their exact joint pairing scored 0.250 over three predictions, and none of the three complete PRs had human comment references. Using multi-turn with repository context in the live API is therefore a principled engineering choice rather than an empirically validated optimum for comment quality.

## 6. System architecture: FastAPI backend and VS Code extension

**Fast mode.** The VS Code extension reads the unstaged `git diff` from the first workspace folder and sends it with the requested mode to the FastAPI backend. Staged-only work and untracked files are excluded. The API parses the unified diff, extracts the 28 V1 features, and runs the baseline balanced Random Forest (`rf_v1_balanced`). The webview panel renders an uncalibrated merge gauge annotated with both the 50% decision boundary and the 72% training merge rate (643/890).

**Metadata sensitivity.** Local working-tree diffs lack PR titles, descriptions, and commit messages, so the API substitutes empty text and assumes one commit. Holding all code and structural features fixed on the 224-PR holdout while applying these exact defaults changed 67 classifications, reducing balanced V1 accuracy from 172/224 (76.8%) to 159/224 (71.0%).

**Deep mode.** Opting into deep mode runs a two-turn progressive review using capped diff excerpts and lightweight repository context derived from hunk headings. Because Groq retired `llama-3.1-8b-instant`, the live backend defaults to Qwen (`qwen-plus` via DashScope's OpenAI-compatible endpoint) while remaining configurable via environment variables. Both historical benchmark grids ran on Groq, and no comparative Qwen benchmark was run. Any missing key or provider failure degrades gracefully to HTTP 200 with the ML score and an actionable warning. Client-side anchoring resolves comments to line, file, or inferred-file precision with explicit visual indicators, leaving unmatched comments unanchored rather than guessed.

**Data handling.** The default backend binds to loopback (`127.0.0.1:8000`). Any configured remote server receives the full unstaged diff, and deep mode transmits code excerpts to the configured external provider. The extension prompts for confirmation before deep mode or non-default backend URLs. API disk caching is opt-in (`CODE_REVIEW_AI_CACHE=1`), whereas experiment grid runners persist local caches independently.

## 7. Conclusion

Balanced class weighting improved detection of unmerged PRs at an explicit false-alarm cost, and temporal re-evaluation demonstrated how label resolution timing and metadata availability shift model comparisons. Combining fast local ML scoring with opt-in, gracefully degrading LLM review comments yields a practical editor workflow while keeping experimental limitations transparent. Future work should record editor diffs prospectively and collect human judgments on comment correctness, relevance, and actionability.

See the [development guide](https://github.com/MarlenMM/code-review-ai/blob/main/docs/development.md) for testing, packaging, and report compilation, and the [evaluation guide](https://github.com/MarlenMM/code-review-ai/blob/main/docs/evaluation.md) for offline reproduction commands.
