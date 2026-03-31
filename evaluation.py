"""
evaluation.py
RAG Evaluation Module — compares chunking strategies and measures retrieval quality.

Metrics computed:
  - Retrieval precision  (how relevant are retrieved chunks?)
  - Answer faithfulness  (does the answer stay within retrieved context?)
  - Chunk coverage       (how much of the context is actually used?)
  - Latency              (how long does each step take?)
"""

import time
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings

import config

logger = logging.getLogger(__name__)


# ─── Data classes ────────────────────────────────────────────────────────────

@dataclass
class ChunkStrategy:
    name: str
    chunk_size: int
    chunk_overlap: int


@dataclass
class EvalResult:
    strategy_name: str
    chunk_size: int
    chunk_overlap: int
    num_chunks: int
    avg_chunk_length: float
    retrieval_score: float          # 0-1: keyword overlap between query and chunks
    faithfulness_score: float       # 0-1: answer words found in retrieved context
    chunk_coverage: float           # 0-1: fraction of context words used in answer
    embed_latency_sec: float
    query_latency_sec: float
    answer: str
    sources_used: int


# ─── Scoring helpers ─────────────────────────────────────────────────────────

def _keyword_overlap(query: str, chunks: List[Document]) -> float:
    """
    Simple retrieval precision proxy:
    fraction of query keywords found in the retrieved chunks.
    """
    if not chunks:
        return 0.0
    query_words = set(query.lower().split())
    chunk_text  = " ".join(c.page_content for c in chunks).lower()
    chunk_words = set(chunk_text.split())
    if not query_words:
        return 0.0
    overlap = query_words & chunk_words
    return round(len(overlap) / len(query_words), 3)


def _faithfulness(answer: str, chunks: List[Document]) -> float:
    """
    Answer faithfulness proxy:
    fraction of answer words (>4 chars) that appear in the retrieved context.
    Longer words are more meaningful content words.
    """
    if not answer or not chunks:
        return 0.0
    context_text = " ".join(c.page_content for c in chunks).lower()
    context_words = set(context_text.split())
    answer_words  = [w.lower() for w in answer.split() if len(w) > 4]
    if not answer_words:
        return 0.0
    found = sum(1 for w in answer_words if w in context_words)
    return round(found / len(answer_words), 3)


def _chunk_coverage(answer: str, chunks: List[Document]) -> float:
    """
    How much of the retrieved context was 'used' by the answer.
    Measured as fraction of context sentences containing answer keywords.
    """
    if not answer or not chunks:
        return 0.0
    context = " ".join(c.page_content for c in chunks)
    sentences = [s.strip() for s in context.split(".") if s.strip()]
    if not sentences:
        return 0.0
    answer_kws = set(w.lower() for w in answer.split() if len(w) > 4)
    covered = sum(
        1 for s in sentences
        if any(kw in s.lower() for kw in answer_kws)
    )
    return round(covered / len(sentences), 3)


# ─── Main evaluator ──────────────────────────────────────────────────────────

class RAGEvaluator:
    """
    Evaluates different chunking strategies on a set of test questions.
    Uses your existing VectorStoreManager and LLMHandler under the hood.
    """

    STRATEGIES = [
        ChunkStrategy("Small  (500/50)",   chunk_size=500,  chunk_overlap=50),
        ChunkStrategy("Medium (1000/200)", chunk_size=1000, chunk_overlap=200),
        ChunkStrategy("Large  (1500/300)", chunk_size=1500, chunk_overlap=300),
    ]

    DEFAULT_QUESTIONS = [
        "What is RAG and how does it work?",
        "What are the main components of LangChain?",
        "How does a vector database store and search data?",
        "What is the difference between greedy decoding and top-k sampling?",
        "What is the purpose of prompt engineering?",
    ]

    def __init__(self, documents: List[Document]):
        """
        Args:
            documents: Already-loaded raw Document objects (before chunking).
        """
        self.documents = documents
        self.embeddings = OllamaEmbeddings(
            model=config.EMBEDDING_MODEL,
            base_url=config.OLLAMA_BASE_URL,
        )

    def _chunk_documents(self, strategy: ChunkStrategy) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=strategy.chunk_size,
            chunk_overlap=strategy.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_documents(self.documents)

    def _build_temp_store(self, chunks: List[Document]):
        """Build a temporary in-memory Chroma store for evaluation."""
        import chromadb
        from langchain_chroma import Chroma
        from chromadb.config import Settings

        client = chromadb.Client(Settings(anonymized_telemetry=False))
        store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            client=client,
            collection_name="eval_temp",
        )
        return store

    def evaluate_strategy(
        self,
        strategy: ChunkStrategy,
        questions: List[str],
        llm_handler,
    ) -> List[EvalResult]:
        """Run all test questions against one chunking strategy."""
        print(f"\n  ▶ Strategy: {strategy.name}")

        # 1. Chunk
        chunks = self._chunk_documents(strategy)
        avg_len = (
            sum(len(c.page_content) for c in chunks) / len(chunks)
            if chunks else 0
        )
        print(f"    Chunks: {len(chunks)} | Avg length: {avg_len:.0f} chars")

        # 2. Embed + store (measure latency)
        t0 = time.time()
        store = self._build_temp_store(chunks)
        embed_latency = round(time.time() - t0, 2)

        retriever = store.as_retriever(search_kwargs={"k": 4})

        results = []
        for q in questions:
            print(f"    Q: {q[:60]}...")

            # 3. Retrieve
            t1 = time.time()
            retrieved = retriever.invoke(q)
            query_latency = round(time.time() - t1, 2)

            # 4. Generate answer
            from langchain_core.prompts import PromptTemplate
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.runnables import RunnablePassthrough

            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template=(
                    "Answer ONLY from context.\n\n"
                    "CONTEXT:\n{context}\n\n"
                    "QUESTION: {question}\n\nANSWER:"
                ),
            )
            context_text = "\n\n".join(d.page_content for d in retrieved)

            try:
                chain = (
                    {"context": lambda _: context_text, "question": RunnablePassthrough()}
                    | prompt
                    | llm_handler._get_llm()
                    | StrOutputParser()
                )
                answer = chain.invoke(q)
            except Exception as e:
                answer = f"[Error: {e}]"

            # 5. Score
            ret_score  = _keyword_overlap(q, retrieved)
            faith_score = _faithfulness(answer, retrieved)
            coverage    = _chunk_coverage(answer, retrieved)

            results.append(EvalResult(
                strategy_name   = strategy.name,
                chunk_size      = strategy.chunk_size,
                chunk_overlap   = strategy.chunk_overlap,
                num_chunks      = len(chunks),
                avg_chunk_length= round(avg_len, 1),
                retrieval_score = ret_score,
                faithfulness_score = faith_score,
                chunk_coverage  = coverage,
                embed_latency_sec  = embed_latency,
                query_latency_sec  = query_latency,
                answer          = answer[:200],
                sources_used    = len(retrieved),
            ))

        return results

    def run_full_evaluation(
        self,
        questions: List[str] = None,
        llm_handler=None,
    ) -> Dict[str, Any]:
        """
        Run evaluation across all 3 chunking strategies.
        Returns a summary dict suitable for display in Streamlit.
        """
        if questions is None:
            questions = self.DEFAULT_QUESTIONS

        if llm_handler is None:
            from llm_handler import LLMHandler
            llm_handler = LLMHandler()

        all_results: List[EvalResult] = []

        for strategy in self.STRATEGIES:
            results = self.evaluate_strategy(strategy, questions, llm_handler)
            all_results.extend(results)

        # Aggregate per strategy
        summary = {}
        for strategy in self.STRATEGIES:
            strat_results = [r for r in all_results if r.strategy_name == strategy.name]
            if not strat_results:
                continue
            summary[strategy.name] = {
                "chunk_size":         strategy.chunk_size,
                "chunk_overlap":      strategy.chunk_overlap,
                "num_chunks":         strat_results[0].num_chunks,
                "avg_chunk_length":   strat_results[0].avg_chunk_length,
                "avg_retrieval_score":    round(sum(r.retrieval_score    for r in strat_results) / len(strat_results), 3),
                "avg_faithfulness":       round(sum(r.faithfulness_score for r in strat_results) / len(strat_results), 3),
                "avg_chunk_coverage":     round(sum(r.chunk_coverage     for r in strat_results) / len(strat_results), 3),
                "embed_latency_sec":      strat_results[0].embed_latency_sec,
                "avg_query_latency_sec":  round(sum(r.query_latency_sec  for r in strat_results) / len(strat_results), 3),
            }

        # Pick best strategy (highest faithfulness)
        best = max(summary, key=lambda k: summary[k]["avg_faithfulness"])
        return {"strategies": summary, "best_strategy": best, "raw": all_results}
