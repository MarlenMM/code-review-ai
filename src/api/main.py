"""Review unified diffs with the baseline V1 forest and optional LLM comments."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.api.diff_parsing import parse_unified_diff
from src.api.llm_review import generate_review_comments
from src.api.ml_features import compute_v1_features
from src.api.ml_model import MODEL_NAME, predict_merge_probability

app = FastAPI(
    title="Code Review AI",
    description=(
        "The V1 Random Forest estimates a merge score from a unified diff and optional metadata. "
        "Deep mode can send code to an external provider (Qwen by default) for two turns. "
        "Prompt and response caching for this API is opt-in."
    ),
    version="1.2.0",
)


class ReviewRequest(BaseModel):
    diff: str = Field(..., min_length=1, description="A unified diff, e.g. the output of `git diff`.")
    title: str | None = Field(None, description="PR/change title (optional).")
    description: str | None = Field(None, description="PR/change description or body (optional).")
    commit_messages: list[str] | None = Field(
        None, description="Commit messages for this change, in order (optional)."
    )
    repo: str | None = Field(
        None, description="Repository, e.g. 'owner/name' (optional; only used to phrase the deep-mode prompt)."
    )
    mode: Literal["fast", "deep"] = Field(
        "fast",
        description=(
            "'fast': local ML inference on the backend. "
            "'deep': request review comments from the configured provider. Quota may apply."
        ),
    )


class ReviewResponse(BaseModel):
    mode: str
    n_files_changed: int
    merge_probability: float = Field(description="Uncalibrated model score for the merged class.")
    merge_prediction: Literal["MERGE", "CLOSE"]
    ml_model: str
    features: dict[str, float]
    review_comments: list[str] | None = None
    llm_config: str | None = None
    llm_warning: str | None = None


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    """Check process liveness only. Use /ready for ML availability."""
    return {"status": "ok"}


@app.get("/ready", responses={503: {"description": "ML inference unavailable"}})
def ready() -> dict[str, str]:
    """Exercise fast inference. Provider credentials are optional."""
    try:
        files = parse_unified_diff("--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n")
        score = predict_merge_probability(compute_v1_features(files))
        if not 0 <= score <= 1:
            raise ValueError("Invalid model score")
    except Exception as exc:
        raise HTTPException(503, "ML inference unavailable") from exc
    return {"status": "ready", "model": MODEL_NAME}


@app.post("/review", response_model=ReviewResponse)
def review(request: ReviewRequest) -> ReviewResponse:
    files = parse_unified_diff(request.diff)
    if not files:
        raise HTTPException(
            422,
            "Could not parse any changed files from `diff`; expected unified-diff "
            "format (e.g. `git diff` output).",
        )

    features = compute_v1_features(
        files,
        title=request.title or "",
        description=request.description or "",
        commit_messages=request.commit_messages,
    )
    probability = predict_merge_probability(features)
    prediction: Literal["MERGE", "CLOSE"] = "MERGE" if probability >= 0.5 else "CLOSE"

    review_comments = None
    llm_config = None
    llm_warning = None
    if request.mode == "deep":
        result = generate_review_comments(files, repo=request.repo, title=request.title)
        review_comments = result.comments
        llm_config = result.config_label
        llm_warning = result.warning

    return ReviewResponse(
        mode=request.mode,
        n_files_changed=len(files),
        merge_probability=round(probability, 4),
        merge_prediction=prediction,
        ml_model=MODEL_NAME,
        features=features,
        review_comments=review_comments,
        llm_config=llm_config,
        llm_warning=llm_warning,
    )
