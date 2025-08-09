# main.py
import streamlit as st
from utils import load_pdf, chunk_text
from rag_chain import create_vector_store, get_qa_chain

st.set_page_config(page_title="Agentic RAG", layout="wide")
st.title("🔍 Agentic RAG from PDF")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with open("docs/temp.pdf", "wb") as f:
        f.write(uploaded_file.read())
    
    st.success("PDF uploaded!")

    if st.button("Process PDF"):
        text = load_pdf("docs/temp.pdf")
        chunks = chunk_text(text)
        vs = create_vector_store(chunks)
        qa_chain = get_qa_chain(vs)
        st.session_state.qa_chain = qa_chain
        st.success("PDF processed!")

if "qa_chain" in st.session_state:
    question = st.text_input("Ask a question from the PDF")
    if question:
        answer = st.session_state.qa_chain.run(question)
        st.write("Answer:", answer)