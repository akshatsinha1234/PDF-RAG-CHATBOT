
import streamlit as st
import tempfile
import os
import hashlib

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.retrievers import (
    EnsembleRetriever,
    BM25Retriever
)
from langchain_core.messages import HumanMessage, AIMessage


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 PDF RAG Chatbot")
st.write("Upload a PDF and ask questions about its contents.")


# ---------------- SESSION STATE ----------------

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# ---------------- MODELS ----------------

@st.cache_resource
def load_models():
    embedding_model = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )

    model = ChatOllama(
        model="qwen3:8b"
    )

    return embedding_model, model


# ---------------- PDF PROCESSING ----------------

def process_pdf(pdf_bytes, file_name):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(pdf_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(docs)

    finally:
        os.unlink(temp_path)

    embedding_model, model = load_models()

    # Create a fresh in-memory Chroma collection
    collection_id = hashlib.md5(pdf_bytes).hexdigest()[:12]

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=f"pdf_{collection_id}"
    )

    chroma_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6}
    )

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 5

    ensemble_retriever = EnsembleRetriever(
        retrievers=[
            bm25_retriever,
            chroma_retriever
        ],
        weights=[0.5, 0.5]
    )

    return ensemble_retriever, model, len(chunks)


# ---------------- PROMPT ----------------

prompt = PromptTemplate(
    template="""
You are a helpful PDF information extraction assistant.

Answer the user's question using ONLY the provided PDF context.

Instructions:
1. Never guess or invent information.
2. If the question asks for multiple items, extract ALL relevant items.
3. Do not skip any relevant records.
4. Preserve names, subject codes, dates and timings exactly.
5. If a field is missing, mention "Not specified".
6. For multiple records, organize the answer in a table.
7. If information is unavailable, clearly say so.

PDF Context:
{content}

Question:
{query}

Chat History:
{chat_history}

Answer:
""",
    input_variables=[
        "content",
        "query",
        "chat_history"
    ]
)


# ---------------- PDF UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    file_hash = hashlib.md5(pdf_bytes).hexdigest()

    if st.session_state.processed_file != file_hash:

        if st.button("Process PDF"):

            with st.spinner("Processing PDF and creating embeddings..."):

                try:
                    retriever, model, total_chunks = process_pdf(
                        pdf_bytes,
                        uploaded_file.name
                    )

                    st.session_state.retriever = retriever
                    st.session_state.model = model
                    st.session_state.processed_file = file_hash
                    st.session_state.chat_history = []

                    st.success(
                        f"PDF processed successfully! "
                        f"{total_chunks} chunks created."
                    )

                except Exception as e:
                    st.error(f"Error processing PDF: {e}")


# ---------------- CHAT INTERFACE ----------------

if st.session_state.retriever is not None:

    st.divider()

    st.subheader("Ask your PDF")

    # Display previous conversation
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    with st.form("query_form"):

        query = st.text_area(
            "Enter your question",
            placeholder="Ask anything about your PDF..."
        )

        submit = st.form_submit_button("Submit")

    if submit and query.strip():

        retriever = st.session_state.retriever
        model = st.session_state.model

        # Convert history into readable text for PromptTemplate
        history_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in st.session_state.chat_history
        )

        def format_docs(documents):
            return "\n\n".join(
                doc.page_content for doc in documents
            )

        parallel_chain = RunnableParallel({
            "query": RunnablePassthrough(),
            "content": retriever | RunnableLambda(format_docs),
            "chat_history": lambda _: history_text
        })

        parser = StrOutputParser()

        chain = parallel_chain | prompt | model | parser

        # Display user question
        st.session_state.chat_history.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner("Searching PDF and generating answer..."):

                try:
                    result = chain.invoke(query)

                    st.markdown(result)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": result
                    })

                except Exception as e:
                    st.error(f"Error generating response: {e}")

