import re
from dataclasses import dataclass
from typing import Iterable

from answer_eval.models import EvaluationItem, EvaluationResponse, EvaluationResult, EvaluationSummary, ScoringMode


TOKEN_PATTERN = re.compile(r"\b\w+\b")
NEGATION_TERMS = {"no", "not", "never", "cannot", "cant", "incorrect", "false"}
NEGATION_WINDOW = 4


@dataclass(frozen=True)
class ScoreResult:
    score: float
    reason: str
    is_exact_match: bool = False


def normalize_text(value: str | None) -> str:
    if value is None:
        return ""
    return value.strip().lower()


def tokenize(value: str) -> set[str]:
    return set(TOKEN_PATTERN.findall(value.lower()))


def tokenize_ordered(value: str) -> list[str]:
    return TOKEN_PATTERN.findall(value.lower())


def has_negated_match(reference_tokens: set[str], model_answer: str) -> bool:
    model_tokens = tokenize_ordered(model_answer)

    for index, token in enumerate(model_tokens):
        if token not in reference_tokens:
            continue

        context_start = max(0, index - NEGATION_WINDOW)
        context = model_tokens[context_start:index]
        if any(context_token in NEGATION_TERMS for context_token in context):
            return True

    return False


def score_against_reference(
    normalized_reference: str,
    normalized_model: str,
    scoring_mode: ScoringMode,
) -> ScoreResult:
    if normalized_reference == normalized_model:
        return ScoreResult(
            score=1.0,
            reason="exact match after normalization",
            is_exact_match=True,
        )

    if scoring_mode == "exact":
        return ScoreResult(score=0.0, reason="not an exact match after normalization")

    reference_tokens = tokenize(normalized_reference)
    model_tokens = tokenize(normalized_model)

    if not reference_tokens or not model_tokens:
        return ScoreResult(score=0.0, reason="no reference tokens found in model answer")

    matching_tokens = reference_tokens.intersection(model_tokens)

    if matching_tokens and has_negated_match(matching_tokens, normalized_model):
        return ScoreResult(score=0.0, reason="reference token found near negation")

    if scoring_mode == "jaccard":
        score = len(matching_tokens) / len(reference_tokens.union(model_tokens))
    else:
        score = len(matching_tokens) / len(reference_tokens)

    if score == 0.0:
        reason = "no reference tokens found in model answer"
    elif scoring_mode == "jaccard":
        reason = "jaccard token overlap"
    elif score == 1.0:
        reason = "all reference tokens found in model answer"
    else:
        reason = "partial token overlap"

    return ScoreResult(score=round(score, 4), reason=reason)


def best_score(results: list[ScoreResult]) -> ScoreResult:
    if not results:
        return ScoreResult(score=0.0, reason="missing reference_answer")

    exact_result = next((result for result in results if result.is_exact_match), None)
    if exact_result is not None:
        return exact_result

    return max(results, key=lambda result: result.score)


def score_answer(
    reference_answer: str | None,
    model_answer: str | None,
    scoring_mode: ScoringMode = "token_overlap",
    accepted_answers: Iterable[str] | None = None,
) -> ScoreResult:
    normalized_references = [
        normalized_answer
        for normalized_answer in [normalize_text(reference_answer), *(normalize_text(answer) for answer in accepted_answers or [])]
        if normalized_answer
    ]
    normalized_model = normalize_text(model_answer)

    if not normalized_references:
        return ScoreResult(score=0.0, reason="missing reference_answer")

    if not normalized_model:
        return ScoreResult(score=0.0, reason="missing model_answer")

    results = [score_against_reference(reference, normalized_model, scoring_mode) for reference in normalized_references]
    return best_score(results)


def evaluate_items(items: Iterable[EvaluationItem]) -> EvaluationResponse:
    results: list[EvaluationResult] = []
    exact_matches = 0
    failed_items = 0

    for item in items:
        score_result = score_answer(
            item.reference_answer,
            item.model_answer,
            item.scoring_mode,
            item.accepted_answers,
        )
        exact_matches += int(score_result.is_exact_match)
        failed_items += int(score_result.score == 0.0)

        results.append(
            EvaluationResult(
                id=item.id,
                score=score_result.score,
                reason=score_result.reason,
            )
        )

    number_of_items = len(results)
    average_score = round(sum(result.score for result in results) / number_of_items, 4) if number_of_items else 0.0

    return EvaluationResponse(
        items=results,
        summary=EvaluationSummary(
            average_score=average_score,
            number_of_items=number_of_items,
            exact_matches=exact_matches,
            failed_items=failed_items,
        ),
    )
