# Building and verifying Code Review AI

The [quickstart](../README.md#run-locally) uses Python 3.14, Node.js 22.12+ and npm. The Python lock includes the versions that load the published scikit-learn models and reproduce the structural features. Only load trusted joblib files.

## Service and editor

```mermaid
flowchart LR
    A[Unstaged Git diff] --> B[VS Code]
    B --> C[FastAPI]
    C --> D[28 V1 features]
    D --> E[Balanced forest]
    C -. Deep mode .-> F[Two-turn provider review]
    E --> G[Review panel]
    F --> G
```

The default backend listens on loopback. `GET /health` checks the process, `GET /ready` checks model inference and `POST /review` accepts a unified diff. A missing model makes readiness fail. A missing provider key leaves fast mode available.

![FastAPI docs with health, readiness and review endpoints](images/api_docs_demo.png)

![Loading, empty diff and backend connection states](images/panel_states_demo.png)

## Checks

Run from the repository root in an activated Python environment.

```bash
python -m pip install -r requirements.txt
python -m pip check
ruff check .
python -m pytest tests -q
cd vscode-extension
npm ci
npm test
npm run package
npm audit
```

[CI](../.github/workflows/ci.yml) runs lint, a real-model review and readiness smoke test, the Python and TypeScript suites and packaging. The [integration suite](../vscode-extension/README.md#verify-the-build) runs separately in VS Code. [Shared Git fixtures](../tests/fixtures/git_diffs.json) cover repeated signs, UTF-8 quoting, spaces, renames and line locations.

Edit `requirements.in` to change direct dependencies. Regenerate `requirements.txt` using the command in its header. Before accepting a new lock, check the shipped model and repeat the [offline evaluation](evaluation.md#reproduce-offline). The extension pins transitive glob and minimatch versions through npm overrides. Recheck both the integration runner and VSIX when updating them.

For dependency review, use `uvx pip-audit -r requirements.txt` and `npm audit`. The December 2026 review flagged [Pillow ImageMath](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) in the plotting dependencies. The audit listed no fixed version. The project does not call ImageMath directly. Recheck the advisory when refreshing the lock.

## Build the report

From the repository root, use Pandoc with XeLaTeX to regenerate `reports/final_report.pdf`:

```bash
cd reports
pandoc final_report.md --pdf-engine=xelatex -o final_report.pdf
```

See the [technical report](../reports/final_report.md) and [evaluation notes](evaluation.md) for the full methodology and follow-up analysis.
