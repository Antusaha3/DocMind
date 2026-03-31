"""
eval_app.py  —  Standalone Streamlit page for RAG Evaluation
Run with:  python -m streamlit run eval_app.py
"""
import streamlit as st
import pandas as pd
import time

st.set_page_config(
    page_title="DocMind — RAG Evaluation",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
#MainMenu, footer { visibility: hidden; }
.metric-card {
    background: #1e293b;
    border-radius: 10px;
    padding: 16px 20px;
    border: 1px solid #334155;
    text-align: center;
}
.metric-val  { font-size: 1.8rem; font-weight: 700; color: #6366f1; }
.metric-label{ font-size: 0.8rem; color: #94a3b8; margin-top: 4px; }
.best-badge  {
    background: #d1fae5; color: #065f46;
    border-radius: 99px; padding: 2px 10px;
    font-size: 0.75rem; font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.title("📊 RAG Evaluation Dashboard")
st.caption("Compare chunking strategies — retrieval quality, faithfulness & latency")
st.divider()

# ── Sidebar: upload docs + questions ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Evaluation Setup")
    st.divider()

    uploaded_files = st.file_uploader(
        "Upload documents to evaluate on",
        type=["pdf", "txt", "docx", "md"],
        accept_multiple_files=True,
    )

    st.markdown("### 📝 Test Questions")
    st.caption("One question per line")
    default_qs = (
        "What is RAG and how does it work?\n"
        "What are the main components of LangChain?\n"
        "How does a vector database work?\n"
        "What is the difference between greedy and top-k decoding?\n"
        "What is prompt engineering?"
    )
    questions_text = st.text_area("Questions", value=default_qs, height=160)
    questions = [q.strip() for q in questions_text.splitlines() if q.strip()]

    st.divider()
    run_btn = st.button("🚀 Run Evaluation", type="primary", use_container_width=True,
                        disabled=not uploaded_files)
    if not uploaded_files:
        st.info("👆 Upload at least one document to start.")


# ── Main area ─────────────────────────────────────────────────────────────────
if not uploaded_files:
    st.info("👈 Upload documents in the sidebar and click **Run Evaluation**.")
    st.markdown("""
    ### What this evaluates:
    | Metric | Description |
    |--------|-------------|
    | **Retrieval Score** | How many query keywords appear in retrieved chunks |
    | **Faithfulness** | How many answer words come from the retrieved context |
    | **Chunk Coverage** | How much of the context was reflected in the answer |
    | **Embed Latency** | Time to embed all chunks into ChromaDB |
    | **Query Latency** | Time to retrieve relevant chunks per question |

    ### 3 Strategies Compared:
    - 🔵 **Small** — chunk_size=500, overlap=50
    - 🟣 **Medium** — chunk_size=1000, overlap=200 *(project default)*
    - 🟠 **Large** — chunk_size=1500, overlap=300
    """)

elif run_btn:
    with st.spinner("Loading documents…"):
        # Load documents
        import sys, os
        sys.path.insert(0, os.path.dirname(__file__))
        from document_processor import DocumentProcessor
        from llm_handler import LLMHandler
        from evaluation import RAGEvaluator

        processor = DocumentProcessor()
        all_docs = []
        for f in uploaded_files:
            chunks, _ = processor.process_uploaded_file(f)
            # Get raw docs (we need pre-split docs for evaluator)
            all_docs.extend(chunks)

    with st.spinner("Running evaluation across 3 chunking strategies — this takes a few minutes…"):
        progress = st.progress(0, text="Starting…")

        llm = LLMHandler()
        evaluator = RAGEvaluator(all_docs)

        progress.progress(10, text="Strategy 1/3: Small chunks…")
        t_start = time.time()
        results = evaluator.run_full_evaluation(questions=questions, llm_handler=llm)
        total_time = round(time.time() - t_start, 1)
        progress.progress(100, text="Done!")

    st.success(f"✅ Evaluation complete in {total_time}s")
    st.divider()

    summary = results["strategies"]
    best    = results["best_strategy"]

    # ── Metric cards ──────────────────────────────────────────────────────────
    st.markdown("## 🏆 Strategy Comparison")
    cols = st.columns(len(summary))

    for col, (name, data) in zip(cols, summary.items()):
        badge = ' <span class="best-badge">⭐ Best</span>' if name == best else ""
        with col:
            st.markdown(f"**{name}**{badge}", unsafe_allow_html=True)
            st.metric("Faithfulness",    f"{data['avg_faithfulness']:.1%}")
            st.metric("Retrieval Score", f"{data['avg_retrieval_score']:.1%}")
            st.metric("Coverage",        f"{data['avg_chunk_coverage']:.1%}")
            st.metric("Chunks created",  data["num_chunks"])
            st.metric("Avg chunk size",  f"{data['avg_chunk_length']:.0f} chars")
            st.metric("Query latency",   f"{data['avg_query_latency_sec']}s")

    st.divider()

    # ── Bar charts ────────────────────────────────────────────────────────────
    st.markdown("## 📈 Visual Comparison")

    df = pd.DataFrame([
        {
            "Strategy":    name,
            "Faithfulness":     d["avg_faithfulness"],
            "Retrieval Score":  d["avg_retrieval_score"],
            "Chunk Coverage":   d["avg_chunk_coverage"],
            "Query Latency (s)":d["avg_query_latency_sec"],
        }
        for name, d in summary.items()
    ]).set_index("Strategy")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Quality Metrics**")
        st.bar_chart(df[["Faithfulness", "Retrieval Score", "Chunk Coverage"]])
    with c2:
        st.markdown("**Query Latency (seconds)**")
        st.bar_chart(df[["Query Latency (s)"]])

    st.divider()

    # ── Full results table ────────────────────────────────────────────────────
    st.markdown("## 📋 Detailed Results Table")
    raw = results["raw"]
    rows = []
    for r in raw:
        rows.append({
            "Strategy":       r.strategy_name,
            "Chunk Size":     r.chunk_size,
            "Overlap":        r.chunk_overlap,
            "Retrieval":      f"{r.retrieval_score:.1%}",
            "Faithfulness":   f"{r.faithfulness_score:.1%}",
            "Coverage":       f"{r.chunk_coverage:.1%}",
            "Query Latency":  f"{r.query_latency_sec}s",
            "Answer Preview": r.answer[:120] + "…",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.divider()

    # ── Recommendation ────────────────────────────────────────────────────────
    st.markdown("## 💡 Recommendation")
    best_data = summary[best]
    st.success(f"""
    **Best strategy: {best}**

    - Chunk size: **{best_data['chunk_size']}** chars | Overlap: **{best_data['chunk_overlap']}** chars
    - Average faithfulness score: **{best_data['avg_faithfulness']:.1%}**
    - Average retrieval score: **{best_data['avg_retrieval_score']:.1%}**

    ➡️ Update your `.env` file:
    ```
    CHUNK_SIZE={best_data['chunk_size']}
    CHUNK_OVERLAP={best_data['chunk_overlap']}
    ```
    """)
