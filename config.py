"""
config.py
Central configuration for DocMind RAG System.
All settings read from .env file via python-dotenv.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Directories ───────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
DOCS_DIR        = BASE_DIR / "uploaded_docs"
VECTOR_DB_DIR   = BASE_DIR / "vectorDB"
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"

for _dir in [DOCS_DIR, VECTOR_DB_DIR, SAMPLE_DOCS_DIR]:
    _dir.mkdir(exist_ok=True)

# ── LLM (Ollama — local, free) ────────────────────────────────────────────────
LLM_PROVIDER    = "ollama"
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5:1.5b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── Embeddings (Ollama) ───────────────────────────────────────────────────────
EMBEDDING_PROVIDER = "ollama"
EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# ── Document Processing ───────────────────────────────────────────────────────
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",    1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))

SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".md", ".docx", ".doc"]

# ── Vector DB ─────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = str(VECTOR_DB_DIR)
COLLECTION_NAME    = "rag_documents"
RETRIEVAL_K        = 4

# ── LLM settings ─────────────────────────────────────────────────────────────
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.3))

# ── UI ────────────────────────────────────────────────────────────────────────
PAGE_TITLE = "DocMind"
PAGE_ICON  = "🧠"
