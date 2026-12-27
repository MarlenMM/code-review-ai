# Code Review AI

[![CI](https://github.com/MarlenMM/code-review-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/MarlenMM/code-review-ai/actions/workflows/ci.yml)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB.svg)](requirements.txt)
[![License MIT](https://img.shields.io/badge/license-MIT-1a7f37.svg)](LICENSE)

Code Review AI pairs a **VS Code extension** with a **FastAPI service** to review unstaged Git changes. A local **Random Forest** trained on **890 unflagged pull requests** (from a 1,494-PR corpus across five open-source repositories) scores merge likelihood from 28 diff, structural, and textual features, while an optional two-turn **LLM review** generates inline comments anchored back to changed lines in the editor.

[Run locally](#run-locally) · [Architecture](#architecture) · [Empirical results](#empirical-results) · [Technical report](reports/final_report.pdf) · [Evaluation details](docs/evaluation.md)

<img src="docs/images/vscode_panel_demo.png" width="530" alt="VS Code review panel with a 58% model score and two illustrative comments linked to lines in metrics.py" />

*Offline example showing a model score for a Python diff and two illustrative comments. The 72% reference marks the training merge rate (643/890). The score is uncalibrated.*

## Architecture

```mermaid
flowchart LR
    A[Unstaged Git diff] --> B[VS Code Extension]
    B --> C[FastAPI Service]
    C --> D[28 V1 Features<br/>diff + AST/CFG + text]
    D --> E[Balanced Random Forest]
    C -. Deep mode .-> F[Two-turn LLM Review]
    E --> G[Review Panel &<br/>Inline Highlights]
    F --> G
```

**Core stack:** Python 3.14 · FastAPI · scikit-learn · pandas / PyArrow · tree-sitter (TypeScript, C#) + Python `ast` / `staticfg` · HTTP LLM providers (Qwen for live reviews, Gemini optional; Groq in the recorded experiments) · TypeScript VS Code extension (zero runtime npm dependencies) · GitHub Actions CI.

## Empirical results

The study compares traditional ML classifiers (SVM, Random Forest) against LLM prompting strategies across **1,494 closed PRs** from `microsoft/vscode`, `dotnet/runtime`, `dotnet/aspnetcore`, `microsoft/semantic-kernel`, and `home-assistant/core` (1,075 merged, 72.0% pooled merge rate).

| Evaluation track | Sample | Key finding | Caveat |
| --- | --- | --- | --- |
| **Dataset & AI detection** | 1,494 PRs (380 AI-flagged, 1,114 unflagged) | 65.3% flagged vs. 74.2% unflagged pooled merge rate; a random check of 40 flagged PRs found **no false positives**; a check of all 19 commit-trail cases found **at least 2** | Oversamples coding-agent PRs; pooled rate reverses in 2 of 5 repos; both checks measure precision, not recall |
| **ML baseline (holdout)** | 890 train / 224 test (184 merged, 40 unmerged) | Balanced V1 forest detected **17/40** unmerged PRs (76.8% accuracy, 0.626 macro-F1) vs. **10/40** for plain V1 (82.1% accuracy, 0.615) and **0/40** for always-merge (82.1%, 0.451) | Balanced weighting trades false alarms (29 vs. 10) for minority-class recall |
| **Closure-aware timing check** | Same 224 test PRs; 209–821 eligible train PRs per project | With strictly closed training outcomes and forward validation, balanced V1 detected **23/40** (72.3% accuracy, 0.622 macro-F1) and balanced V2 reached **84.4%** accuracy (**17/40**, 0.700 macro-F1) | Retrospective snapshots; shipped API still serves the baseline V1 forest |
| **LLM review (unflagged PRs)** | 16 holdout PRs (14 merged, 2 unmerged; 512 cells) | Two settings (`few_shot` + commit messages, `role_based` + metadata) matched plain V1 at **15/16** (0.816 macro-F1); balanced V1 scored **12/16** (0.590); pooled LLM macro-F1 was 0.525 | Small skewed subset; only 5 PRs had human review comment references |
| **LLM review (AI-flagged PRs)** | 3 complete PRs (2 merged, 1 unmerged; 148 cells incl. 4 partial) | Only conversational prompts (`self_reflection` 3/5, `multi_turn` 2/4) detected the unmerged PR; `multi_turn` macro-F1 was 0.486 (12 preds) and `diff_repo_context` 0.498 (15 preds), while their exact pairing scored 0.250 (3 preds) | Both grids ran on Groq; they do not establish live Qwen performance or comment usefulness |

A PR can close for reasons unrelated to its code. These experiments measure **merge outcomes**, not code safety or comment usefulness. Full methodology and offline reproduction commands live in [`docs/evaluation.md`](docs/evaluation.md) and [`docs/data.md`](docs/data.md).

## Run locally

Requires **Python 3.14** and Git. The repository includes the fitted pipelines and processed inputs. Fast mode requires no API key. Commands below target macOS or Linux shells.

```bash
git clone https://github.com/MarlenMM/code-review-ai.git
cd code-review-ai
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open [the API docs](http://127.0.0.1:8000/docs). `GET /health` checks process liveness. [`GET /ready`](http://127.0.0.1:8000/ready) executes a live model prediction and returns HTTP 503 if inference fails.

In a second terminal from the repository root, use **Node.js 22.12+** and the VS Code `code` CLI to package and install the extension:

```bash
cd vscode-extension
npm ci
npm run package
code --install-extension code-review-ai-1.2.0.vsix
```

Open a Git repository in VS Code, modify and save a tracked file, then run **Code Review AI: Review Current Changes** from the Command Palette. See the [extension guide](vscode-extension/README.md) for settings, click-to-jump anchoring, VSIX installation without the CLI, and integration tests.

### Modes and data handling

The extension reads the unstaged `git diff` from the **first workspace folder** and sends it with the selected mode to `codeReviewAi.backendUrl` (default `http://127.0.0.1:8000`). Staged-only changes and untracked files are excluded. Only point `backendUrl` at a trusted server.

- **Fast mode (default):** Runs the local Random Forest on the backend without any LLM call. Because the editor omits PR titles, descriptions, and commit messages, the backend fills default text values and assumes one commit (see the [metadata sensitivity check](docs/evaluation.md#what-the-extension-can-see)).
- **Deep mode (opt-in):** Sends file paths, capped code excerpts, and hunk-heading context to the configured provider (**Qwen by default**) for a two-turn review. The extension prompts for confirmation before deep reviews or non-default backends. Missing keys or provider failures degrade gracefully to the ML score plus a warning.
- **Configuration:** Copy [`.env.example`](.env.example) to `.env`, set `DASHSCOPE_API_KEY`, and restart the backend to enable deep mode. API disk caching is off unless `CODE_REVIEW_AI_CACHE=1` (when enabled, prompts and responses are written under `data/llm_cache/`). Experiment grid runners manage their own local cache.

## Documentation and repository map

| Area | Links |
| --- | --- |
| Data & ML pipeline | [Mining](src/mining) · [Features](src/features) · [Training & validation](src/ml) · [Data provenance](docs/data.md) · [Results](results/tables) |
| API & VS Code extension | [FastAPI backend](src/api) · [LLM prompts & scoring](src/llm) · [VS Code extension](vscode-extension) · [Panel design rules](docs/design-constraints.md) |
| Engineering & CI | [Development & testing guide](docs/development.md) · [CI workflow](.github/workflows/ci.yml) |
| Evaluation & reports | [Technical report (PDF)](reports/final_report.pdf) · [Report source](reports/final_report.md) · [Evaluation guide](docs/evaluation.md) · [Overview deck](reports/slides.pptx) |

Software is licensed under the [MIT license](LICENSE). See [data provenance and reuse](docs/data.md) for upstream dataset terms and [CITATION.cff](CITATION.cff) for citation metadata.
