from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st

from guards import guard

from rag import SYSTEM_PROMPT

from mock_llm import (
    hash_embed,
    mock_answer,
    FALLBACK,
    REFUSAL
)


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Airtel Care Desk",
    page_icon="🎧",
    layout="centered"
)
@st.cache_resource
def load_resources():

    # Read selected retrieval configuration
    with open(
        OUTPUT_DIR / "rag_choice.json",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    # Read policy knowledge base
    articles = pd.read_csv(
        DATA_DIR / "kb_articles.csv",
        keep_default_na=False
    )

    chunks = []

    for row in articles.itertuples(index=False):

        text = row.text

        if config["strategy"] == "article":

            chunks.append(text)

        elif config["strategy"] == "window":

            words = text.split()

            for start in range(
                0, len(words) - 10, 10
            ):

                chunk = " ".join(
                    words[start:start + 20]
                )

                chunks.append(chunk)

        else:

            raise ValueError(
                "Unknown chunking strategy"
            )

    # Generate chunk embeddings once
    embeddings = np.asarray(
        [hash_embed(chunk) for chunk in chunks],
        dtype=float
    )

    return config, chunks, embeddings
def answer_question(question):

    config, chunks, embeddings = load_resources()

    # Generate query embedding
    query_embedding = np.asarray(
        hash_embed(question),
        dtype=float
    )

    # Cosine similarity for unit vectors
    similarities = embeddings @ query_embedding

    # Stable ranking
    ranked_indices = np.argsort(
        -similarities,
        kind="stable"
    )

    best_similarity = float(
        similarities[ranked_indices[0]]
    )

    # Apply selected threshold
    if best_similarity < config["threshold"]:

        return FALLBACK

    # Retrieve top-k policy chunks
    top_indices = ranked_indices[:config["k"]]

    chunk_texts = [
        chunks[index]
        for index in top_indices
    ]

    # Build grounded prompt
    prompt = (
        SYSTEM_PROMPT
        + "\nFACTS:\n"
        + "\n".join(chunk_texts)
        + "\nQUESTION: "
        + question
    )

    # Generate offline answer
    answer = mock_answer(prompt)

    return answer
st.title("Airtel Care Desk")

st.caption(
    "Ask a question about Airtel policies "
    "and customer support."
)
if "history" not in st.session_state:

    st.session_state.history = []
question = st.text_input(
    "Ask the care desk",
    key="question"
)
if st.button("Ask", key="ask"):

    decision = guard(question)

    # Block invalid questions
    if decision != "allow":

        outcome = f"Blocked: {decision}"

        status = "Blocked"

        st.warning(outcome)

    else:

        # Retrieve a grounded answer
        outcome = answer_question(question)

        if outcome in (FALLBACK, REFUSAL):

            status = "Fallback or refusal"

            st.error(outcome)

        else:

            status = "Answered"

            st.success(outcome)

    # Save every question and outcome
    st.session_state.history.append({

        "question": question,

        "outcome": outcome,

        "status": status
    })
    st.sidebar.title("Conversation History")

st.sidebar.caption(
    f"Total questions: "
    f"{len(st.session_state.history)}"
)


if not st.session_state.history:

    st.sidebar.markdown(
        "No questions asked yet."
    )


for index, entry in enumerate(
    st.session_state.history,
    start=1
):

    st.sidebar.markdown(
        f"**Question {index}**"
    )

    st.sidebar.text(
        entry["question"] or "(Empty input)"
    )

    st.sidebar.markdown(
        f"**Status:** {entry['status']}"
    )

    st.sidebar.text(
        entry["outcome"]
    )

    st.sidebar.divider()