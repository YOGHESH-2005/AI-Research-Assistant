import streamlit as st
from rag_engine import build_vector_store, ask_question

st.title("AI Research Assistant")

st.write("Upload PDFs in the data folder and ask questions.")

if st.button("Build Knowledge Base"):
    build_vector_store()
    st.success("Knowledge base created!")

question = st.text_input("Ask a question")

if question:

    answer = ask_question(question)

    st.write("### Answer")
    st.write(answer)