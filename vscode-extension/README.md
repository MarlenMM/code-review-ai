# Code Review AI for VS Code

Review unstaged changes with a local model score and optional AI comments. This extension requires the [Code Review AI backend](https://github.com/MarlenMM/code-review-ai#run-locally). Use the backend and extension from the same checkout.

## Install from source

Use Git, VS Code 1.85 or newer, and Node.js 22.12 or newer for development. Start the Python service from the repository root. From `vscode-extension/` run the following commands.

```bash
npm ci
npm run package
code --install-extension code-review-ai-1.2.0.vsix
```

Alternatively, choose **Extensions → Install from VSIX…** and select the generated file. For development, open `vscode-extension/` in VS Code and press F5.

## Review a change

1. Open a Git repository as the first workspace folder. Save an edit to a tracked file and check `git diff`. Staged-only changes and untracked files are excluded.
2. Run **Code Review AI: Review Current Changes**. The extension sends the complete unstaged diff and mode to the backend. It does not supply a PR title, description or commit messages.
3. Read the model score. The original V1 forest predicts MERGE at 50% or above. The training merge rate was 643/890. The score is uncalibrated and the model has limited metadata in the editor.
4. In deep mode, click a linked comment to jump to the estimated location. The panel distinguishes line matches, file matches and inferred files. Some comments have no reliable target. Run **Code Review AI: Clear Review Highlights** to clear editor decorations.

## Privacy and settings

- `codeReviewAi.backendUrl` defaults to `http://127.0.0.1:8000`. Any server you configure receives the full diff. The extension asks before sending to a different backend.
- `codeReviewAi.mode` defaults to `fast`, which uses only backend ML inference. Selecting `deep` prompts for confirmation before sending. The provider can receive file paths, code excerpts and hunk context. Two turns can use paid quota.
- The backend defaults to Qwen. Configure `DASHSCOPE_API_KEY` on the server. The result names the model when it succeeds. Provider errors leave the ML result available with a warning.
- API caching defaults to off. A server configured with `CODE_REVIEW_AI_CACHE=1` saves prompts and responses under `data/llm_cache/`. Changing the setting requires a restart and leaves prior files in place. Check the server and provider policies before sharing sensitive code.

## Verify the build

`npm test` compiles the extension and runs the unit tests. Run from a full checkout because both parsers use the same Git fixtures.

For integration testing, start the backend on the default port, verify `/ready` and point the runner at a disposable Git repository with a saved, unstaged edit.

```bash
CODE_REVIEW_AI_TEST_WORKSPACE=/absolute/path/to/fixture npm run test:integration
```

The runner launches a separate VS Code profile. It downloads VS Code unless `CODE_REVIEW_AI_TEST_VSCODE` points to a local executable. Check for skipped tests if either prerequisite is missing.
