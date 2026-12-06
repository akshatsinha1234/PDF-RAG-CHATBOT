# PDF RAG Chatbot

A local Retrieval-Augmented Generation (RAG) PDF question-answering project built with **LangChain**, **Chroma**, **BM25**, **Ollama**, and **Streamlit**.

## Features

- **Hybrid Retrieval**: Combines semantic vector search (`Chroma`) with keyword search (`BM25Retriever`) via `EnsembleRetriever` (`0.5 / 0.5` weights).
- **Local LLM & Embeddings**: Uses Ollama (`qwen3:8b` for generation and `qwen3-embedding:0.6b` for embeddings).
- **Web UI & CLI**: Includes a Streamlit web app (`app.py`) and an interactive CLI (`main.py`).

## Project Structure

```text
.
├── app.py              # Streamlit web UI (in-memory Chroma + Process PDF button)
├── main.py             # Interactive CLI chatbot (persistent ./chroma_db)
├── requirements.txt    # Python dependencies
├── .gitignore          # Excludes venv, chroma_db, PDFs, and caches
└── README.md
```

## Prerequisites

1. **Python 3.10+**
2. **[Ollama](https://ollama.com/)** installed and running locally.
3. Pull the required models:

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

## Installation

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

### Streamlit Web App

```bash
streamlit run app.py
```

Upload a PDF file, click **Process PDF**, and ask questions about its contents.

### Interactive CLI

`main.py` loads a local PDF file by filename. Place your PDF in the project root (local `.pdf` files are ignored by `.gitignore`), update the filename in `PyPDFLoader(...)` if needed, and run:

```bash
python main.py
```
