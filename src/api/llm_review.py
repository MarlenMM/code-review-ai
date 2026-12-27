"""Optional two-turn review using diff excerpts and context from hunk headings.

The strategy and context are a design choice. Experiment 4 used Groq and
had three complete PRs without human comment references. Its merge scores
cannot establish comment quality or performance on Qwen, the live default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from src.api.diff_parsing import ParsedFile
from src.llm.prompts import (
    AugmentedContext,
    Exp4ContextTier,
    Exp4Strategy,
    Task,
    build_exp4,
    build_lightweight_repo_context,
    parse_review_comments,
)
from src.llm.providers import (
    PROVIDERS,
    CachedChatProvider,
    LLMAPIError,
    LLMQuotaExceededError,
)
from src.llm.run_exp4_grid import (
    GROQ_RUN_MAX_DIFF_CHARS,
    GROQ_RUN_MAX_FILE_CHARS,
    GROQ_RUN_MAX_OUTPUT_TOKENS,
)

STRATEGY = Exp4Strategy.MULTI_TURN
TIER = Exp4ContextTier.DIFF_REPO_CONTEXT
TASK = Task.REVIEW_COMMENT

DEFAULT_PROVIDER = "qwen"


@dataclass(frozen=True)
class DeepReviewResult:
    comments: list[str] | None
    config_label: str | None
    warning: str | None


@lru_cache(maxsize=1)
def _provider() -> CachedChatProvider:
    """Reuse the client. Explicitly opt in to storing code on disk."""
    name = os.environ.get("CODE_REVIEW_AI_LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    provider_cls = PROVIDERS.get(name)
    if provider_cls is None:
        raise ValueError(
            f"Unknown CODE_REVIEW_AI_LLM_PROVIDER={name!r}; "
            f"expected one of {sorted(PROVIDERS)}."
        )
    client = provider_cls()
    client.cache_enabled = os.getenv("CODE_REVIEW_AI_CACHE") == "1"
    return client


def _render_diff_for_llm(files: list[ParsedFile], max_total_chars: int, max_file_chars: int) -> str:
    """Same largest-churn-first, capped assembly as
    `context_builder.build_diff_text`, adapted to a `ParsedFile` list
    instead of a `files_changed` DataFrame.

    The caps are the Groq-era ones from `run_exp4_grid.py` and are deliberately
    kept after the move to Qwen: they are what Experiment 4's prompts were
    measured under, so keeping them keeps deep mode's request identical in
    shape to the grid's. Qwen's context window is far larger, so they are now
    conservative rather than binding -- raising them would be a change to the
    configuration, not a free win, and is untested."""
    ordered = sorted(files, key=lambda f: f.additions + f.deletions, reverse=True)
    parts: list[str] = []
    total = 0
    n_omitted = 0
    for f in ordered:
        patch = f.patch
        if patch and len(patch) > max_file_chars:
            patch = patch[:max_file_chars] + "\n... [file diff truncated]"
        block = (
            f"--- {f.filename} ({f.status})\n{patch}"
            if patch else f"--- {f.filename} ({f.status}, no textual diff)"
        )
        if total + len(block) > max_total_chars:
            n_omitted += 1
            continue
        parts.append(block)
        total += len(block)

    text = "\n\n".join(parts)
    if n_omitted:
        text += f"\n\n... [{n_omitted} additional changed file(s) omitted for length]"
    return text or "(no file diff available)"


def generate_review_comments(
    files: list[ParsedFile], *, repo: str | None = None, title: str | None = None,
) -> DeepReviewResult:
    """Run the deep-mode LLM pass. Never raises: any provider/network/quota
    failure comes back as a `DeepReviewResult` with `comments=None` and a
    human-readable `warning`, so a provider outage, an exhausted quota or a
    missing API key degrades the `/review` endpoint to fast-mode-only output
    instead of a 500 -- the LLM pass is additive, not load-bearing.

    The warnings name the provider that actually failed rather than a
    hard-coded one; a message reading "Groq quota exhausted" while the request
    went to Qwen would mislead the user."""
    diff_text = _render_diff_for_llm(files, GROQ_RUN_MAX_DIFF_CHARS, GROQ_RUN_MAX_FILE_CHARS)
    repo_context = build_lightweight_repo_context([
        {"filename": f.filename, "status": f.status, "patch": f.patch} for f in files
    ])
    context = AugmentedContext(diff=diff_text, repo_context=repo_context, repo=repo, title=title)
    conversation = build_exp4(TASK, STRATEGY, context, TIER)

    provider = None
    try:
        provider = _provider()
        response = provider.generate_conversation(
            conversation, max_output_tokens=GROQ_RUN_MAX_OUTPUT_TOKENS
        )
    except LLMQuotaExceededError as exc:
        return DeepReviewResult(None, None, f"{_provider_label(provider)} quota exhausted: {exc}")
    except LLMAPIError as exc:
        return DeepReviewResult(None, None, f"LLM call failed: {exc}")
    except Exception as exc:  # missing API key, bad provider name, network, ...
        return DeepReviewResult(None, None, f"LLM unavailable: {exc}")

    parsed = parse_review_comments(response.final_text)
    label = f"{provider.provider_name.lower()}/{provider.model} {STRATEGY.value} @ {TIER.value}"
    return DeepReviewResult(parsed.comments, label, None)


def _provider_label(provider: CachedChatProvider | None) -> str:
    """Name the provider in a warning even when construction itself failed
    (`provider` is still None at that point)."""
    return provider.provider_name if provider is not None else "LLM provider"
