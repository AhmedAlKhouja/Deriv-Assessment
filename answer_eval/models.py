from typing import Literal

from pydantic import BaseModel, Field


ScoringMode = Literal["token_overlap", "exact", "jaccard"]


class EvaluationItem(BaseModel):
    id: str | None = None
    prompt: str | None = None
    reference_answer: str | None = None
    accepted_answers: list[str] = Field(default_factory=list)
    model_answer: str | None = None
    scoring_mode: ScoringMode = "token_overlap"


class EvaluationRequest(BaseModel):
    items: list[EvaluationItem]


class EvaluationResult(BaseModel):
    id: str | None
    score: float
    reason: str


class EvaluationSummary(BaseModel):
    average_score: float
    number_of_items: int
    exact_matches: int
    failed_items: int


class EvaluationResponse(BaseModel):
    items: list[EvaluationResult]
    summary: EvaluationSummary
