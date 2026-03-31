"""
document_processor.py
Handles document ingestion: loading PDF / TXT / DOCX / Web URLs,
then chunking with overlap for context preservation.

Follows class lecture RAG Ingestion Pipeline:
  Documents → Clean → Chunk → (pass to VectorStore for Embed)
"""
import logging
from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    WebBaseLoader,
)

import config

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Loads documents from multiple formats and splits them into chunks.
    Supported: PDF, TXT, MD, DOCX, Web URLs.
    """

    def __init__(
        self,
        chunk_size: int    = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap

        # RecursiveCharacterTextSplitter respects natural language boundaries
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def process_uploaded_file(self, uploaded_file) -> Tuple[List[Document], str]:
        """
        Save a Streamlit UploadedFile to disk, load and chunk it.
        Returns (chunks, saved_path).
        """
        save_path = config.DOCS_DIR / uploaded_file.name
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        chunks = self._load_and_chunk(str(save_path))
        logger.info(f"'{uploaded_file.name}' → {len(chunks)} chunks")
        return chunks, str(save_path)

    def process_url(self, url: str) -> List[Document]:
        """Load a web page by URL, chunk it, tag metadata."""
        try:
            loader = WebBaseLoader(url)
            docs   = loader.load()
            chunks = self.splitter.split_documents(docs)
            for c in chunks:
                c.metadata.setdefault("source", url)
                c.metadata["doc_type"] = "web"
            logger.info(f"URL '{url}' → {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Failed to load URL {url}: {e}")
            raise

    def process_multiple(
        self,
        uploaded_files: List = None,
        urls: List[str]      = None,
    ) -> List[Document]:
        """Process a mix of files and URLs, return combined chunks."""
        all_chunks: List[Document] = []
        for f in (uploaded_files or []):
            chunks, _ = self.process_uploaded_file(f)
            all_chunks.extend(chunks)
        for url in (urls or []):
            if url.strip():
                all_chunks.extend(self.process_url(url.strip()))
        logger.info(f"Total chunks: {len(all_chunks)}")
        return all_chunks

    @staticmethod
    def validate_file(file) -> Tuple[bool, str]:
        """Return (is_valid, reason_message)."""
        if file is None:
            return False, "No file provided."
        ext = Path(file.name).suffix.lower()
        if ext not in config.SUPPORTED_EXTENSIONS:
            return False, f"Unsupported format '{ext}'. Allowed: {config.SUPPORTED_EXTENSIONS}"
        size_mb = file.size / (1024 * 1024)
        if size_mb > 50:
            return False, f"File too large ({size_mb:.1f} MB). Max 50 MB."
        return True, "OK"

    # ── Private ───────────────────────────────────────────────────────────────

    def _load_and_chunk(self, file_path: str) -> List[Document]:
        ext    = Path(file_path).suffix.lower()
        loader = self._get_loader(file_path, ext)
        docs   = loader.load()
        for d in docs:
            d.metadata["doc_type"] = ext.lstrip(".")
        return self.splitter.split_documents(docs)

    def _get_loader(self, path: str, ext: str):
        if ext == ".pdf":
            return PyPDFLoader(path)
        elif ext in (".txt", ".md"):
            return TextLoader(path, encoding="utf-8")
        elif ext in (".docx", ".doc"):
            return Docx2txtLoader(path)
        else:
            raise ValueError(f"No loader for extension: {ext}")
