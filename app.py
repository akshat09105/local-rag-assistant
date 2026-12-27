"""Streamlit web UI for the RAG system.

Run with:
    streamlit run app.py
"""

import streamlit as st

from config import settings
from rag.pipeline import answer, build_index

st.set_page_config(page_title="Local RAG", page_icon="📚", layout="wide")
st.title("📚 Ask your documents")

with st.sidebar:
    st.header("Index")
    st.caption(f"Documents: `{settings.data_dir}`")
    st.caption(f"Chat model: `{settings.chat_model}`")
    st.caption(f"Embedding model: `{settings.embed_model}`")
    if st.button("Build / rebuild index", use_container_width=True):
        with st.spinner("Reading, chunking and embedding documents..."):
            try:
                count = build_index()
                st.success(f"Indexed {count} chunks.")
            except Exception as exc:  # show any setup problem in the UI
                st.error(str(exc))

question = st.text_input("Your question", placeholder="What does the document say about ...?")

if question:
    with st.spinner("Searching and generating an answer..."):
        try:
            reply, sources = answer(question)
        except FileNotFoundError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(f"Something went wrong: {exc}. Is Ollama running?")
        else:
            st.markdown(reply)

            if sources:
                with st.expander("Retrieved sources"):
                    for i, src in enumerate(sources, start=1):
                        st.markdown(f"**[{i}] {src['source']}** — similarity {src['score']}")
                        st.text(src["text"][:600] + ("..." if len(src["text"]) > 600 else ""))
