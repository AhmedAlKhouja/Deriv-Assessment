import json
import uuid

import streamlit as st
from pydantic import ValidationError

from answer_eval.evaluator import evaluate_items
from answer_eval.models import EvaluationItem


SAMPLE_PROMPT = "What planet do humans live on?"
SAMPLE_REFERENCE = "Earth"
SAMPLE_MODEL_ANSWER = "Humans live on Earth."
SAMPLE_BATCH = [
    {
        "id": "1",
        "prompt": "What is 2 + 2?",
        "reference_answer": "4",
        "model_answer": "The answer is 4.",
    },
    {
        "id": "2",
        "prompt": "Name one primary color.",
        "reference_answer": "red",
        "model_answer": "blue",
    },
    {
        "id": "3",
        "prompt": "What planet do humans live on?",
        "reference_answer": "Earth",
        "model_answer": "Humans live on Earth.",
    },
    {
        "id": "4",
        "prompt": "Reply with exactly: approved",
        "reference_answer": "approved",
        "model_answer": "Approved",
        "scoring_mode": "exact",
    },
]


def initialize_state() -> None:
    if "evaluations" not in st.session_state:
        st.session_state.evaluations = []
    if "batch_response" not in st.session_state:
        st.session_state.batch_response = None


def parse_accepted_answers(value: str) -> list[str]:
    return [answer.strip() for answer in value.split(",") if answer.strip()]


def build_item(
    prompt: str,
    reference_answer: str,
    accepted_answers: list[str],
    model_answer: str,
    scoring_mode: str,
) -> EvaluationItem:
    return EvaluationItem(
        id=str(uuid.uuid4())[:8],
        prompt=prompt,
        reference_answer=reference_answer,
        accepted_answers=accepted_answers,
        model_answer=model_answer,
        scoring_mode=scoring_mode,
    )


def main() -> None:
    st.set_page_config(page_title="Answer Evaluation Chat", layout="centered")
    initialize_state()

    st.title("Answer Evaluation Chat")
    st.caption("Test model answers against reference answers using deterministic local scoring.")

    with st.sidebar:
        st.header("Settings")
        scoring_mode = st.radio(
            "Scoring mode",
            options=["token_overlap", "exact", "jaccard"],
            format_func=lambda value: {
                "token_overlap": "Token overlap",
                "exact": "Exact match",
                "jaccard": "Jaccard overlap",
            }[value],
        )
        st.divider()
        if st.button("Clear history", use_container_width=True):
            st.session_state.evaluations = []
            st.session_state.batch_response = None
            st.rerun()

    single_tab, batch_tab = st.tabs(["Single answer", "Batch JSON"])

    with single_tab:
        with st.form("evaluation_form", clear_on_submit=False):
            prompt = st.text_area("Prompt", value=SAMPLE_PROMPT)
            reference_answer = st.text_input("Reference answer", value=SAMPLE_REFERENCE)
            accepted_answers_text = st.text_input("Accepted answers, comma-separated", value="")
            model_answer = st.text_area("Model answer", value=SAMPLE_MODEL_ANSWER)
            submitted = st.form_submit_button("Evaluate answer")

        if submitted:
            try:
                accepted_answers = parse_accepted_answers(accepted_answers_text)
                item = build_item(prompt, reference_answer, accepted_answers, model_answer, scoring_mode)
                response = evaluate_items([item])
                result = response.items[0]

                st.session_state.evaluations.append(
                    {
                        "id": result.id,
                        "prompt": prompt,
                        "reference_answer": reference_answer,
                        "accepted_answers": accepted_answers,
                        "model_answer": model_answer,
                        "scoring_mode": scoring_mode,
                        "score": result.score,
                        "reason": result.reason,
                    }
                )
                st.rerun()
            except ValidationError as error:
                st.error(f"Invalid evaluation item: {error}")

        for entry in st.session_state.evaluations:
            with st.chat_message("user"):
                st.write(entry["prompt"])
            with st.chat_message("assistant"):
                st.write(entry["model_answer"])
            with st.chat_message("assistant"):
                st.metric("Score", f'{entry["score"]:.2f}')
                st.write(entry["reason"])

        if st.session_state.evaluations:
            scores = [entry["score"] for entry in st.session_state.evaluations]
            failed_items = sum(score == 0.0 for score in scores)
            exact_matches = sum(
                entry["reason"] == "exact match after normalization" for entry in st.session_state.evaluations
            )

            st.divider()
            st.subheader("Session summary")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Average", f"{sum(scores) / len(scores):.2f}")
            col2.metric("Items", len(scores))
            col3.metric("Exact", exact_matches)
            col4.metric("Failed", failed_items)

    with batch_tab:
        batch_json = st.text_area("Evaluation items JSON", value=json.dumps(SAMPLE_BATCH, indent=2), height=320)
        if st.button("Evaluate batch", use_container_width=True):
            try:
                parsed_items = json.loads(batch_json)
                if not isinstance(parsed_items, list):
                    raise ValueError("Batch input must be a JSON list.")

                items = [EvaluationItem(**item) for item in parsed_items]
                response = evaluate_items(items)
                st.session_state.batch_response = response.model_dump()

                st.success("Batch evaluated")
            except (TypeError, ValueError, ValidationError) as error:
                st.error(str(error))

        if st.session_state.batch_response:
            summary = st.session_state.batch_response["summary"]
            response_json = json.dumps(st.session_state.batch_response, indent=2)

            st.divider()
            st.subheader("Batch summary")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Average", f'{summary["average_score"]:.2f}')
            col2.metric("Items", summary["number_of_items"])
            col3.metric("Exact", summary["exact_matches"])
            col4.metric("Failed", summary["failed_items"])

            st.json(st.session_state.batch_response)
            st.download_button(
                "Download results JSON",
                data=response_json,
                file_name="evaluation_results.json",
                mime="application/json",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
