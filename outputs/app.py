import json
import os
import sys

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE if os.path.isdir(os.path.join(HERE, "data")) else os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guards import guard
from mock_llm import FALLBACK, REFUSAL

try:
    from rag import RAGStore
except ModuleNotFoundError:
    from reg import RAGStore

DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")


@st.cache_resource
def load_rag():
    with open(os.path.join(OUT, "rag_choice.json"), encoding="utf-8") as f:
        choice = json.load(f)
    kb_df = pd.read_csv(os.path.join(DATA, "kb_articles.csv"))
    store = RAGStore(kb_df, choice["strategy"])
    return store, choice


st.title("Airtel Care & Retention Desk")

if "history" not in st.session_state:
    st.session_state.history = []

store, choice = load_rag()

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        ans = store.answer(question, k=choice["k"], threshold=choice["threshold"])
        outcome = ans
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
    st.session_state.history.append({"question": question, "outcome": outcome})

with st.sidebar:
    st.header("Session History")
    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()
