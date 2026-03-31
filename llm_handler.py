"""
llm_handler.py
Manages the Ollama LLM, RAG chain, and conversation history.

Follows class lecture architecture:
  Retrieved Chunks + Prompt Template + User Input → LLM → Generated Answer
"""
import logging
from typing import Any, Dict, List, Optional

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import OllamaLLM

import config

logger = logging.getLogger(__name__)


# ── RAG Prompt Template ───────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are DocMind, an expert document analyst.
Answer the question using ONLY the information provided in the context below.

CONTEXT FROM DOCUMENTS:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Answer ONLY using facts from the context above
- Be precise and reference specific details
- If the answer is not in the context, respond:
  "This information is not available in the uploaded documents."
- Keep your answer clear and well-structured

ANSWER:""",
)


def _format_docs(docs) -> str:
    """Combine retrieved chunks into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


class LLMHandler:
    """
    Orchestrates the LLM, RAG chain, and conversation memory.
    Uses Ollama (qwen2.5:1.5b) running locally — 100% free.
    """

    def __init__(self):
        self._llm: Optional[OllamaLLM] = None
        self._retriever   = None
        self._chain       = None
        self._history: List[Dict[str, str]] = []
        logger.info(f"LLMHandler ready — model: {config.OLLAMA_MODEL}")

    # ── Chain setup ───────────────────────────────────────────────────────────

    def build_chain(self, retriever):
        """
        Build the LangChain LCEL RAG pipeline:
          retriever → format_docs → prompt → llm → parse
        """
        self._retriever = retriever
        self._chain = (
            {
                "context":  retriever | _format_docs,
                "question": RunnablePassthrough(),
            }
            | RAG_PROMPT
            | self._get_llm()
            | StrOutputParser()
        )
        logger.info("RAG chain built successfully")
        return self._chain

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run a question through the RAG chain.
        Returns dict with 'result' and 'source_documents'.
        """
        if self._chain is None:
            raise ValueError("Chain not initialized. Process documents first.")

        # Retrieve source docs for citation display
        source_docs = self._retriever.invoke(question)

        # Generate answer
        answer = self._chain.invoke(question)

        # Store in conversation history (memory)
        self._history.append({"role": "user",      "content": question})
        self._history.append({"role": "assistant",  "content": answer})

        return {
            "result":           answer,
            "source_documents": source_docs,
        }

    # ── Memory ────────────────────────────────────────────────────────────────

    def get_history(self) -> List[Dict[str, str]]:
        """Return full conversation history."""
        return self._history

    def clear_memory(self):
        """Clear conversation history."""
        self._history = []
        logger.info("Conversation history cleared")

    # ── Provider info ─────────────────────────────────────────────────────────

    @property
    def provider_info(self) -> Dict[str, str]:
        return {
            "provider": "Ollama (local)",
            "model":    config.OLLAMA_MODEL,
            "base_url": config.OLLAMA_BASE_URL,
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _get_llm(self) -> OllamaLLM:
        if self._llm is None:
            self._llm = OllamaLLM(
                model=config.OLLAMA_MODEL,
                base_url=config.OLLAMA_BASE_URL,
                temperature=config.LLM_TEMPERATURE,
            )
        return self._llm
