# Answer Evaluation Service

A small local FastAPI service for scoring AI assistant answers against reference answers.

The service uses deterministic rules only. It does not call external LLM APIs.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the virtual environment with:

```powershell
.venv\Scripts\activate
```

## Run

Run the FastAPI service:

```bash
uvicorn main:app --reload
```

You can also run the app directly from the package:

```bash
uvicorn answer_eval.api:app --reload
```

The service will be available at:

```text
http://localhost:<port>
```

Run the Streamlit frontend in a separate terminal:

```bash
streamlit run streamlit_app.py
```

The frontend uses the same local evaluator code as the API and does not call any external LLM APIs.
It supports single-answer review, batch JSON evaluation, scoring-mode selection, and JSON result downloads.

## API

### Health

```http
GET /health
```

Response:

```json
{
  "status": "ok"
}
```

### Evaluate Answers

```http
POST /evaluate
```

Request:

```json
{
  "items": [
    {
      "id": "1",
      "prompt": "What is 2 + 2?",
      "reference_answer": "4",
      "model_answer": "The answer is 4."
    },
    {
      "id": "2",
      "prompt": "Name one primary color.",
      "reference_answer": "red",
      "accepted_answers": ["blue", "yellow"],
      "model_answer": "blue"
    },
    {
      "id": "3",
      "prompt": "What planet do humans live on?",
      "reference_answer": "Earth",
      "model_answer": "Humans live on Earth."
    },
    {
      "id": "4",
      "prompt": "Reply with exactly: approved",
      "reference_answer": "approved",
      "model_answer": "Approved",
      "scoring_mode": "exact"
    }
  ]
}
```

Example curl:

```bash
curl -X POST http://localhost:<port>/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {
        "id": "1",
        "prompt": "What is 2 + 2?",
        "reference_answer": "4",
        "model_answer": "The answer is 4."
      }
    ]
  }'
```

Response:

```json
{
  "items": [
    {
      "id": "1",
      "score": 1.0,
      "reason": "all reference tokens found in model answer"
    }
  ],
  "summary": {
    "average_score": 1.0,
    "number_of_items": 1,
    "exact_matches": 0,
    "failed_items": 0
  }
}
```

## Scoring Rules

- Trim whitespace and lowercase both answers for exact matching.
- Return `1.0` for an exact match after normalization.
- Return `0.0` if either answer is missing or empty.
- Support `accepted_answers` for alternate valid answers.
- Check for simple negation near matched reference tokens, such as `not`, `never`, or `cannot`.
- By default, otherwise tokenize both answers with light punctuation stripping and calculate reference-token recall:

```text
matching reference tokens / total reference tokens
```

For example, `Earth` compared with `Humans live on Earth.` scores `1.0`.
`Earth` compared with `Humans do not live on Earth.` scores `0.0`.

Each item can optionally set `scoring_mode`:

- `token_overlap`: default mode, allows partial credit through reference-token overlap.
- `exact`: strict mode, returns `1.0` only for an exact match after trimming and lowercasing.
- `jaccard`: token-overlap score using matching tokens divided by all unique tokens.

Example item with accepted answers and strict scoring:

```json
{
  "id": "strict-1",
  "reference_answer": "red",
  "accepted_answers": ["blue", "yellow"],
  "model_answer": "blue",
  "scoring_mode": "exact"
}
```

## Test

```bash
python -m pytest
```

## Tradeoffs And Next Improvements

- The app now handles common tradeoffs with strict mode, accepted answers, Jaccard scoring, simple negation detection, and Streamlit batch review/export.
- The negation rule is intentionally lightweight and may miss complex contradictions or flag unusual wording.
- `accepted_answers` can cover known synonyms, but the app still does not perform semantic paraphrase matching.
- Useful next improvements include per-prompt scoring policies, CSV upload/export, richer result filtering, and persisted evaluation runs.
