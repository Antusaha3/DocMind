# 🧠 DocMind — Auto Document Reader (RAG-Powered)
### Project 5 | AI Quest Intelligence Course

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![LangChain](https://img.shields.io/badge/Framework-LangChain-green)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20Local-purple)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange)

---

## 📌 Overview

**DocMind** is an intelligent document Q&A system built with **Retrieval-Augmented Generation (RAG)**.
Upload PDF, TXT, DOCX files or web URLs — the system indexes them, retrieves relevant passages,
and generates accurate answers **grounded in your source material** with full source citations.
Runs **100% locally and free** using Ollama.

---

## 🏗️ Architecture (from Class Lecture)

```
┌──────────────────────────────────────────────────────────────┐
│                   RAG INGESTION PIPELINE                      │
│                                                              │
│  Documents ──► DocumentProcessor ──► VectorStoreManager      │
│  (PDF/TXT/        Clean + Chunk         Embed + Store        │
│   DOCX/URL)      (1000 chars,          (nomic-embed-text     │
│                   200 overlap)          → ChromaDB)          │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│                   RAG RETRIEVAL PIPELINE                      │
│                                                              │
│  User Question                                               │
│       │                                                      │
│       ▼                                                      │
│  Embed Question ──► Similarity Search ──► Top 4 Chunks       │
│  (nomic-embed)        (ChromaDB)                             │
│       │                                                      │
│       ▼                                                      │
│  RAG Prompt Template                                         │
│  { context: chunks, question: user_input }                   │
│       │                                                      │
│       ▼                                                      │
│  OllamaLLM (qwen2.5:1.5b) ──► Answer + Source Citations     │
└──────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
docmind/
│
├── app.py                  ← Streamlit UI (run this)
├── chatbot.py              ← Main RAG orchestrator
├── document_processor.py   ← PDF/TXT/DOCX/URL loading & chunking
├── vector_store.py         ← ChromaDB + Ollama embeddings
├── llm_handler.py          ← Ollama LLM + RAG chain + memory
├── config.py               ← All settings (reads from .env)
│
├── requirements.txt        ← Python dependencies
├── .env.example            ← Copy to .env
├── .env                    ← Your config (not committed)
│
├── uploaded_docs/          ← Saved uploaded files (auto-created)
├── vectorDB/               ← ChromaDB storage (auto-created)
└── sample_docs/            ← Optional sample documents
```

---

## ✅ Required Features

| # | Feature | Status |
|---|---------|--------|
| 1 | PDF, TXT, DOCX, Web URL support | ✅ |
| 2 | Intelligent chunking with overlap | ✅ 1000 chars / 200 overlap |
| 3 | Vector embedding + similarity search | ✅ ChromaDB + nomic-embed-text |
| 4 | Q&A with source attribution | ✅ Shows chunks + page numbers |
| 5 | Multi-document queries | ✅ All docs in one collection |
| 6 | Conversation mode with context | ✅ Session history memory |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Ollama + qwen2.5:1.5b |
| Embeddings | Ollama + nomic-embed-text |
| Vector DB | ChromaDB (persistent) |
| RAG Framework | LangChain LCEL |
| Document Loading | PyPDF, Docx2txt, WebBaseLoader |
| Text Splitting | RecursiveCharacterTextSplitter |
| UI | Streamlit |

---

## ⚙️ Setup & Run

### Step 1 — Install Python 3.11+
https://www.python.org/downloads/ *(check "Add to PATH")*

### Step 2 — Install Ollama
https://ollama.ai/ → Download for Windows → Install

### Step 3 — Pull required models
```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
```

### Step 4 — Set up project
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Copy config
copy .env.example .env
```

### Step 5 — Start Ollama (keep open)
```bash
ollama serve
```

### Step 6 — Run the app
```bash
python -m streamlit run app.py
```

Open **http://localhost:8501** 🎉

---

## 💡 How to Use

1. Click **Upload Documents & Index** section at the top
2. Drop PDF/TXT/DOCX files or paste web URLs
3. Click **⚡ Process & Index**
4. Type questions in the chat box
5. Expand **📚 source chunks** under each answer to see citations

---

## 🐛 Troubleshooting

| Problem | Fix |
|---------|-----|
| `nomic-embed-text not found` | `ollama pull nomic-embed-text` |
| `Connection refused` | `ollama serve` in separate terminal |
| `ModuleNotFoundError` | `pip install -r requirements.txt` in venv |
| ChromaDB error | Delete `vectorDB/` folder and restart |

---

## 📊 Concepts Applied From Course

| Concept | File |
|---------|------|
| RAG Architecture | `chatbot.py` |
| LangChain LCEL Chain | `llm_handler.py` |
| Document Loaders & Splitters | `document_processor.py` |
| ChromaDB Vector Store | `vector_store.py` |
| Ollama Local LLM | `llm_handler.py` |
| Prompt Engineering | `llm_handler.py` (RAG_PROMPT) |
| Modular Programming | All 5 modules |
| Conversation Memory | `llm_handler.py` (_history) |

---

*Built for AI Quest Intelligence Course — Project 5*
