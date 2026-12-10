import re

import streamlit as st
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import T5ForConditionalGeneration, T5Tokenizer

from extractor import extract_text_from_pdf

MATCH_THRESHOLD = 1.5


def clean_extracted_text(text):
    cleaned = re.sub(r"[_=]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


@st.cache_resource(show_spinner="Loading the search model…")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")


@st.cache_resource(show_spinner="Loading the answer model…")
def load_qa_model():
    model_name = "t5-large"
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    return tokenizer, model


def answer_from_index(question, knowledge_base):
    hits = knowledge_base.similarity_search_with_score(question, k=3)
    passages = [doc.page_content for doc, score in hits if score <= MATCH_THRESHOLD]
    if not passages:
        return "No match found for that question in this document. Try a more specific question."

    context = clean_extracted_text(" ".join(passages))
    tokenizer, model = load_qa_model()
    prompt = f"question: {question}\ncontext: {context}"
    inputs = tokenizer.encode(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = model.generate(inputs, max_length=160, num_beams=4, early_stopping=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def main():
    st.set_page_config(page_title="Docuquery", page_icon="📄", layout="wide")
    st.markdown(
        """
        <style>
          h1 { font-family: Palatino, Georgia, serif; letter-spacing: -0.03em; }
          [data-testid="stSidebar"] { border-right: 1px solid #e2d3c0; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Docuquery")
    st.caption("Ask a question and get an answer from the PDF you upload.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Document")
        uploaded_pdf = st.file_uploader("PDF file", type="pdf")
        if uploaded_pdf and st.button("Read PDF", type="primary"):
            text = ""
            read_failed = False
            try:
                with st.spinner("Reading the PDF…"):
                    text = extract_text_from_pdf(uploaded_pdf)
            except Exception as error:
                read_failed = True
                st.error(f"That PDF could not be read. {error}")
            if text.strip():
                splitter = CharacterTextSplitter(
                    separator="\n",
                    chunk_size=500,
                    chunk_overlap=200,
                    length_function=len,
                )
                chunks = splitter.split_text(text)
                knowledge_base = FAISS.from_texts(chunks, load_embeddings())
                st.session_state.knowledge_base = knowledge_base
                st.session_state.messages = []
                st.session_state.document_name = uploaded_pdf.name
                count = len(chunks)
                label = "passage" if count == 1 else "passages"
                st.success(f"Ready. {count} {label} indexed.")
            elif not read_failed:
                st.error("No text could be read from that PDF.")
        if "document_name" in st.session_state:
            st.caption(st.session_state.document_name)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    ready = "knowledge_base" in st.session_state
    prompt = st.chat_input("Ask a question about the PDF", disabled=not ready)
    if not prompt:
        if not ready:
            st.info("Upload a PDF and choose Read PDF. Then ask something the document actually says.")
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching…"):
            answer = answer_from_index(prompt, st.session_state.knowledge_base)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
