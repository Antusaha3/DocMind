"""
chatbot.py
Main RAG Chatbot orchestrator — ties all components together.

Pipeline (from class lecture):
  Upload → DocumentProcessor → VectorStoreManager → LLMHandler → Answer
"""
import logging
from typing import Any, Dict, List, Optional

from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from llm_handler import LLMHandler
import config

logger = logging.getLogger(__name__)


class RAGChatbot:
    """
    Complete RAG pipeline:
      1. Ingest  — load, chunk, embed, store documents
      2. Retrieve — find relevant chunks for a question
      3. Generate — answer using LLM + retrieved context
    """

    def __init__(self):
        self.doc_processor  = DocumentProcessor()
        self.vector_manager = VectorStoreManager()
        self.llm_handler    = LLMHandler()
        self._ready         = False
        self._doc_sources:  List[str] = []
        logger.info("RAGChatbot initialized")

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest(
        self,
        uploaded_files: List = None,
        urls: List[str]      = None,
    ) -> Dict[str, Any]:
        """
        Process files / URLs → chunk → embed → build vector store → wire LLM chain.
        Returns a status dict.
        """
        try:
            chunks = self.doc_processor.process_multiple(uploaded_files, urls)
            if not chunks:
                return {
                    "success": False,
                    "message": "No content extracted. Check your files or URLs.",
                }

            # Build or update vector store
            if self._ready:
                self.vector_manager.add_documents(chunks)
            else:
                self.vector_manager.create_store(chunks)

            # Wire retriever into LLM chain
            retriever = self.vector_manager.get_retriever()
            self.llm_handler.build_chain(retriever)

            # Track sources
            for f in (uploaded_files or []):
                if f.name not in self._doc_sources:
                    self._doc_sources.append(f.name)
            for url in (urls or []):
                if url.strip() and url.strip() not in self._doc_sources:
                    self._doc_sources.append(url.strip())

            self._ready = True
            logger.info(f"Ingested {len(chunks)} chunks from {len(self._doc_sources)} source(s)")

            return {
                "success":       True,
                "chunks":        len(chunks),
                "total_sources": len(self._doc_sources),
                "message":       f"✅ Indexed {len(chunks)} chunks from {len(self._doc_sources)} source(s).",
            }

        except Exception as e:
            logger.error(f"Ingest error: {e}")
            return {"success": False, "message": f"Error: {e}"}

    # ── Chat ──────────────────────────────────────────────────────────────────

    def chat(self, question: str) -> Dict[str, Any]:
        """
        Ask a question about the indexed documents.
        Returns dict with 'answer' and 'sources'.
        """
        if not self._ready:
            return {
                "answer":  "Please upload and index documents first.",
                "sources": [],
            }
        try:
            response = self.llm_handler.query(question)
            return {
                "answer":  response.get("result", ""),
                "sources": response.get("source_documents", []),
            }
        except Exception as e:
            logger.error(f"Chat error: {e}")
            return {"answer": f"Error: {e}", "sources": []}

    # ── Reset / utils ─────────────────────────────────────────────────────────

    def clear_history(self):
        """Clear conversation memory only."""
        self.llm_handler.clear_memory()

    def reset(self):
        """Full reset — wipe vector store + memory."""
        self.vector_manager.clear()
        self.llm_handler.clear_memory()
        self._ready       = False
        self._doc_sources = []
        logger.info("Chatbot fully reset")

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def doc_count(self) -> int:
        return self.vector_manager.doc_count()

    @property
    def sources(self) -> List[str]:
        return list(self._doc_sources)

    @property
    def provider_info(self) -> Dict[str, str]:
        return self.llm_handler.provider_info
