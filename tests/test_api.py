from fastapi.testclient import TestClient

from answer_eval.api import app


client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_endpoint_lists_available_routes() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["evaluate"] == "/evaluate"
    assert response.json()["docs"] == "/docs"


def test_evaluate_endpoint_returns_scores_and_summary() -> None:
    response = client.post(
        "/evaluate",
        json={
            "items": [
                {
                    "id": "1",
                    "prompt": "What is 2 + 2?",
                    "reference_answer": "4",
                    "model_answer": "The answer is 4.",
                },
                {
                    "id": "2",
                    "prompt": "Reply with exactly: approved",
                    "reference_answer": "approved",
                    "model_answer": "Approved",
                },
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["items"][0]["score"] == 1.0
    assert body["items"][1]["reason"] == "exact match after normalization"
    assert body["summary"] == {
        "average_score": 1.0,
        "number_of_items": 2,
        "exact_matches": 1,
        "failed_items": 0,
    }


def test_evaluate_endpoint_handles_empty_items() -> None:
    response = client.post("/evaluate", json={"items": []})

    assert response.status_code == 200
    assert response.json()["summary"] == {
        "average_score": 0.0,
        "number_of_items": 0,
        "exact_matches": 0,
        "failed_items": 0,
    }


def test_evaluate_endpoint_scores_missing_answer_as_zero() -> None:
    response = client.post(
        "/evaluate",
        json={"items": [{"id": "1", "reference_answer": "approved"}]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["items"][0] == {
        "id": "1",
        "score": 0.0,
        "reason": "missing model_answer",
    }
    assert body["summary"]["failed_items"] == 1


def test_evaluate_endpoint_supports_exact_scoring_mode() -> None:
    response = client.post(
        "/evaluate",
        json={
            "items": [
                {
                    "id": "1",
                    "reference_answer": "Earth",
                    "model_answer": "Humans live on Earth.",
                    "scoring_mode": "exact",
                }
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["items"][0] == {
        "id": "1",
        "score": 0.0,
        "reason": "not an exact match after normalization",
    }
    assert body["summary"]["failed_items"] == 1


def test_evaluate_endpoint_rejects_unknown_scoring_mode() -> None:
    response = client.post(
        "/evaluate",
        json={
            "items": [
                {
                    "id": "1",
                    "reference_answer": "Earth",
                    "model_answer": "Earth",
                    "scoring_mode": "semantic",
                }
            ]
        },
    )

    assert response.status_code == 422


def test_evaluate_endpoint_supports_accepted_answers() -> None:
    response = client.post(
        "/evaluate",
        json={
            "items": [
                {
                    "id": "1",
                    "reference_answer": "red",
                    "accepted_answers": ["blue", "yellow"],
                    "model_answer": "blue",
                }
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["items"][0]["score"] == 1.0
    assert body["items"][0]["reason"] == "exact match after normalization"
    assert body["summary"]["exact_matches"] == 1


def test_evaluate_endpoint_flags_negated_reference_token() -> None:
    response = client.post(
        "/evaluate",
        json={
            "items": [
                {
                    "id": "1",
                    "reference_answer": "Earth",
                    "model_answer": "Humans do not live on Earth.",
                }
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["items"][0] == {
        "id": "1",
        "score": 0.0,
        "reason": "reference token found near negation",
    }
    assert body["summary"]["failed_items"] == 1


def test_evaluate_endpoint_supports_jaccard_scoring_mode() -> None:
    response = client.post(
        "/evaluate",
        json={
            "items": [
                {
                    "id": "1",
                    "reference_answer": "red blue",
                    "model_answer": "red green",
                    "scoring_mode": "jaccard",
                }
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["items"][0]["score"] == 0.3333
    assert body["items"][0]["reason"] == "jaccard token overlap"


def test_evaluate_endpoint_allows_missing_id() -> None:
    response = client.post(
        "/evaluate",
        json={"items": [{"reference_answer": "approved", "model_answer": "approved"}]},
    )

    assert response.status_code == 200
    assert response.json()["items"][0]["id"] is None


def test_evaluate_endpoint_ignores_extra_fields() -> None:
    response = client.post(
        "/evaluate",
        json={
            "items": [
                {
                    "id": "1",
                    "reference_answer": "approved",
                    "model_answer": "approved",
                    "unexpected": "ignored",
                }
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["items"][0]["score"] == 1.0


def test_evaluate_endpoint_requires_items() -> None:
    response = client.post("/evaluate", json={})

    assert response.status_code == 422


def test_evaluate_endpoint_rejects_non_list_items() -> None:
    response = client.post("/evaluate", json={"items": {"id": "1"}})

    assert response.status_code == 422


def test_evaluate_endpoint_rejects_invalid_json() -> None:
    response = client.post(
        "/evaluate",
        content="{bad json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
