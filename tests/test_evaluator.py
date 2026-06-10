from answer_eval.evaluator import evaluate_items, score_answer
from answer_eval.models import EvaluationItem


def test_exact_match_after_normalization() -> None:
    result = score_answer("approved", " Approved ")

    assert result.score == 1.0
    assert result.reason == "exact match after normalization"
    assert result.is_exact_match is True


def test_missing_model_answer_scores_zero() -> None:
    result = score_answer("approved", None)

    assert result.score == 0.0
    assert result.reason == "missing model_answer"


def test_missing_reference_scores_zero() -> None:
    result = score_answer(None, "approved")

    assert result.score == 0.0
    assert result.reason == "missing reference_answer"


def test_empty_reference_scores_zero() -> None:
    result = score_answer("   ", "approved")

    assert result.score == 0.0
    assert result.reason == "missing reference_answer"


def test_empty_model_answer_scores_zero() -> None:
    result = score_answer("approved", "   ")

    assert result.score == 0.0
    assert result.reason == "missing model_answer"


def test_full_reference_token_overlap_with_punctuation() -> None:
    result = score_answer("Earth", "Humans live on Earth.")

    assert result.score == 1.0
    assert result.reason == "all reference tokens found in model answer"


def test_partial_token_overlap() -> None:
    result = score_answer("red blue", "red green")

    assert result.score == 0.5
    assert result.reason == "partial token overlap"


def test_no_token_overlap() -> None:
    result = score_answer("red", "blue")

    assert result.score == 0.0
    assert result.reason == "no reference tokens found in model answer"


def test_exact_scoring_mode_does_not_award_token_overlap() -> None:
    result = score_answer("Earth", "Humans live on Earth.", scoring_mode="exact")

    assert result.score == 0.0
    assert result.reason == "not an exact match after normalization"


def test_exact_mode_allows_normalized_exact_match() -> None:
    result = score_answer("Approved", " approved ", scoring_mode="exact")

    assert result.score == 1.0
    assert result.reason == "exact match after normalization"


def test_accepted_answers_allow_alternate_exact_match() -> None:
    result = score_answer("red", "blue", accepted_answers=["blue", "yellow"])

    assert result.score == 1.0
    assert result.reason == "exact match after normalization"
    assert result.is_exact_match is True


def test_negated_reference_token_scores_zero() -> None:
    result = score_answer("Earth", "Humans do not live on Earth.")

    assert result.score == 0.0
    assert result.reason == "reference token found near negation"


def test_jaccard_scoring_mode_uses_union_denominator() -> None:
    result = score_answer("red blue", "red green", scoring_mode="jaccard")

    assert result.score == 0.3333
    assert result.reason == "jaccard token overlap"


def test_summary_counts() -> None:
    response = evaluate_items(
        [
            EvaluationItem(id="1", reference_answer="approved", model_answer="Approved"),
            EvaluationItem(id="2", reference_answer="red", model_answer="blue"),
            EvaluationItem(id="3", reference_answer="Earth", model_answer="Humans live on Earth."),
            EvaluationItem(id="4", reference_answer="missing", model_answer=None),
        ]
    )

    assert response.summary.number_of_items == 4
    assert response.summary.average_score == 0.5
    assert response.summary.exact_matches == 1
    assert response.summary.failed_items == 2
