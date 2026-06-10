from fastapi import FastAPI, Response

from answer_eval.evaluator import evaluate_items
from answer_eval.models import EvaluationRequest, EvaluationResponse


app = FastAPI(
    title="Answer Evaluation Service",
    description="Scores model answers against reference answers using deterministic local rules.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "Answer Evaluation Service",
        "health": "/health",
        "evaluate": "/evaluate",
        "docs": "/docs",
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.post("/evaluate", response_model=EvaluationResponse)
def evaluate(request: EvaluationRequest) -> EvaluationResponse:
    return evaluate_items(request.items)
