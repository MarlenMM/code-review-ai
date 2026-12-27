# Data provenance and reuse

The July 2026 study collected closed pull requests from [VS Code](https://github.com/microsoft/vscode), [.NET Runtime](https://github.com/dotnet/runtime), [ASP.NET Core](https://github.com/dotnet/aspnetcore), [Semantic Kernel](https://github.com/microsoft/semantic-kernel) and [Home Assistant Core](https://github.com/home-assistant/core). The [mining code](../src/mining/mine_prs.py) uses GitHub GraphQL and REST. The processed inputs are included for offline analysis.

## Sampling and labels

Each project contributed up to 300 closed PRs. The sampler first targeted up to 100 Copilot coding agent PRs per project and then filled the sample with recent closed PRs. This deliberately enriches the sample for agent work. The observed rates do not estimate project-wide AI adoption.

Of 1,494 PRs, 1,075 merged. The [detector](../src/mining/ai_detection.py) flagged 380 for AI authorship or assistance, including human-opened PRs with agent commit evidence. The other 1,114 are described as *unflagged* in the revised analysis. The flag for an AI reviewer is separate.

The [precision check](../results/tables/exp1_precision_check.md) covered 40 randomly sampled flagged PRs and all 19 cases from the secondary commit-trail signal, for 59 distinct PRs with 31 authorship and 37 reviewer assessments. The random sample had no false positives. At least two commit-trail cases (`microsoft/vscode#320230` and `dotnet/runtime#131199`) were false positives, because their agent commits came from work already merged into the main branch. A third (`dotnet/runtime#131198`) is unclear. All three stay in the flagged group, and none was used to train, test or prompt a model. The check does not measure missed AI assistance or guarantee accuracy on other data.

## Public export

The [processed tables](../data/processed) include repository and PR identifiers, dates, outcomes, public logins, review activity, code patches and derived features. The commit table has 6,861 rows. Agent detection can use commit names and email addresses during mining. The public export drops those two fields and masks email-shaped strings, long signed URL parameters and telemetry identifiers in text, paths and patches while preserving character counts and whitespace. This can also mask examples. The baseline feature tables can be rebuilt from these inputs.

These records remain linkable to public GitHub activity. Pattern matching cannot guarantee anonymity. GitHub response caches and LLM request caches are excluded from Git. Re-mining may expose personal data locally and may return different results as repositories change. Keep raw caches private.

## Reuse

The [MIT license](../LICENSE) covers the project software. Third-party code, comments and other contributed material retain their original attribution and applicable terms. Use the repository name, PR number and commit SHA where available to trace the source. Check the upstream project and [GitHub terms](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service) for your intended use. The project license does not grant additional rights to third-party content.
