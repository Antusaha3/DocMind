"""
app.py
DocMind — RAG Document Q&A System
Spectacular full-page UI with animated neural background.
No sidebar upload boxes — everything is inline and beautiful.
"""
import logging
import streamlit as st
from pathlib import Path

from chatbot import RAGChatbot
import config

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind — RAG Document Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Master CSS + Animated Background ─────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"], .stApp {
    font-family: 'DM Sans', sans-serif !important;
    background: #050813 !important;
    color: #e2e8f0 !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="collapsedControl"],
[data-testid="stDecoration"] { display: none !important; }

/* ── Animated neural-network background ── */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background:
        radial-gradient(ellipse 80% 60% at 20% 10%, rgba(99,102,241,0.18) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 80% 80%, rgba(139,92,246,0.14) 0%, transparent 60%),
        radial-gradient(ellipse 50% 40% at 50% 50%, rgba(6,182,212,0.06) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
    animation: bgShift 12s ease-in-out infinite alternate;
}

@keyframes bgShift {
    0%   { opacity: 0.8; transform: scale(1);    }
    50%  { opacity: 1.0; transform: scale(1.04); }
    100% { opacity: 0.8; transform: scale(1);    }
}

/* Floating particles canvas handled via JS below */

/* ── Layout ── */
.main .block-container {
    position: relative;
    z-index: 1;
    max-width: 1100px !important;
    padding: 2rem 2.5rem 4rem !important;
}

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 3.5rem 0 2rem;
    animation: heroIn 0.8s cubic-bezier(.16,1,.3,1) both;
}
@keyframes heroIn {
    from { opacity:0; transform: translateY(-30px); }
    to   { opacity:1; transform: translateY(0); }
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, rgba(99,102,241,.25), rgba(139,92,246,.25));
    border: 1px solid rgba(99,102,241,.4);
    border-radius: 99px;
    padding: 5px 18px;
    font-size: .78rem;
    letter-spacing: .12em;
    text-transform: uppercase;
    color: #a5b4fc;
    margin-bottom: 1.2rem;
    font-family: 'DM Sans', sans-serif;
}
.hero h1 {
    font-family: 'Syne', sans-serif !important;
    font-size: clamp(2.8rem, 5vw, 4.2rem) !important;
    font-weight: 800 !important;
    line-height: 1.1 !important;
    background: linear-gradient(135deg, #e0e7ff 0%, #a5b4fc 40%, #818cf8 70%, #c4b5fd 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    margin-bottom: .6rem !important;
}
.hero p {
    font-size: 1.05rem;
    color: #94a3b8;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.7;
}

/* ── Status pill ── */
.status-bar {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    margin: 1.2rem 0 2rem;
}
.pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 14px;
    border-radius: 99px;
    font-size: .78rem;
    font-weight: 600;
    letter-spacing: .04em;
}
.pill-ready   { background: rgba(16,185,129,.15); color: #34d399; border: 1px solid rgba(16,185,129,.3); }
.pill-waiting { background: rgba(245,158,11,.12);  color: #fbbf24; border: 1px solid rgba(245,158,11,.3); }
.pill-count   { background: rgba(99,102,241,.15);  color: #a5b4fc; border: 1px solid rgba(99,102,241,.3); }
.dot { width:7px; height:7px; border-radius:50%; background:currentColor; animation: pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }

/* ── Glass card ── */
.glass-card {
    background: rgba(15,23,42,.7);
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    border: 1px solid rgba(99,102,241,.2);
    border-radius: 20px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.4rem;
    animation: cardIn .5s cubic-bezier(.16,1,.3,1) both;
}
@keyframes cardIn {
    from { opacity:0; transform: translateY(16px); }
    to   { opacity:1; transform: translateY(0); }
}
.glass-card h3 {
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: #c7d2fe !important;
    margin-bottom: 1rem !important;
    letter-spacing: .06em;
    text-transform: uppercase;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Step cards (welcome) ── */
.steps-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 2rem 0;
}
.step-card {
    background: rgba(15,23,42,.6);
    border: 1px solid rgba(99,102,241,.18);
    border-radius: 16px;
    padding: 1.5rem 1.4rem;
    text-align: center;
    transition: border-color .25s, transform .25s;
    animation: cardIn .5s cubic-bezier(.16,1,.3,1) both;
}
.step-card:hover { border-color: rgba(99,102,241,.5); transform: translateY(-3px); }
.step-num {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    margin: 0 auto .9rem;
    box-shadow: 0 0 20px rgba(99,102,241,.4);
}
.step-card h4 {
    font-family: 'Syne', sans-serif;
    font-size: .95rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: .4rem;
}
.step-card p { font-size: .83rem; color: #64748b; line-height: 1.5; }

/* ── Streamlit widget overrides ── */
/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(15,23,42,.5) !important;
    border: 2px dashed rgba(99,102,241,.35) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
    transition: border-color .25s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(99,102,241,.7) !important;
}
[data-testid="stFileUploader"] * { color: #94a3b8 !important; }

/* Text area */
.stTextArea textarea {
    background: rgba(15,23,42,.8) !important;
    border: 1px solid rgba(99,102,241,.25) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: .9rem !important;
    resize: none !important;
}
.stTextArea textarea:focus {
    border-color: rgba(99,102,241,.6) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,.12) !important;
    outline: none !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: .9rem !important;
    padding: .6rem 1.6rem !important;
    transition: all .25s !important;
    letter-spacing: .04em !important;
    box-shadow: 0 4px 20px rgba(99,102,241,.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(99,102,241,.5) !important;
}

/* Secondary buttons */
.stButton.secondary > button {
    background: rgba(15,23,42,.8) !important;
    border: 1px solid rgba(99,102,241,.3) !important;
    box-shadow: none !important;
    color: #a5b4fc !important;
}
.stButton.secondary > button:hover {
    background: rgba(99,102,241,.1) !important;
    box-shadow: none !important;
}

/* Chat input */
[data-testid="stChatInput"] {
    background: rgba(15,23,42,.9) !important;
    border: 1px solid rgba(99,102,241,.3) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(12px) !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border-radius: 10px !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(15,23,42,.6) !important;
    border: 1px solid rgba(99,102,241,.12) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(12px) !important;
    margin-bottom: .8rem !important;
    animation: msgIn .3s ease both !important;
}
@keyframes msgIn {
    from { opacity:0; transform: translateY(8px); }
    to   { opacity:1; transform: translateY(0); }
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] div { color: #e2e8f0 !important; }

/* Source expander */
[data-testid="stExpander"] {
    background: rgba(6,9,20,.5) !important;
    border: 1px solid rgba(99,102,241,.15) !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary {
    color: #818cf8 !important;
    font-size: .83rem !important;
    font-weight: 600 !important;
}

/* Success / error / info */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border-left-width: 3px !important;
}

/* Spinner */
[data-testid="stSpinner"] > div { color: #818cf8 !important; }

/* Labels */
label, .stTextArea label, .stFileUploader label {
    color: #94a3b8 !important;
    font-size: .8rem !important;
    font-weight: 500 !important;
    letter-spacing: .06em !important;
    text-transform: uppercase !important;
}

/* Divider */
hr { border-color: rgba(99,102,241,.15) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,.4); border-radius: 99px; }
</style>

<!-- ── Floating particle animation ── -->
<canvas id="particles" style="
    position:fixed; top:0; left:0; width:100%; height:100%;
    pointer-events:none; z-index:0; opacity:.35;
"></canvas>
<script>
(function(){
    const c = document.getElementById('particles');
    if (!c) return;
    const ctx = c.getContext('2d');
    let W, H, pts = [];

    function resize(){
        W = c.width  = window.innerWidth;
        H = c.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);

    for(let i=0;i<55;i++) pts.push({
        x: Math.random()*W, y: Math.random()*H,
        vx:(Math.random()-.5)*.35, vy:(Math.random()-.5)*.35,
        r: Math.random()*2+1
    });

    function draw(){
        ctx.clearRect(0,0,W,H);
        pts.forEach(p=>{
            p.x += p.vx; p.y += p.vy;
            if(p.x<0||p.x>W) p.vx*=-1;
            if(p.y<0||p.y>H) p.vy*=-1;
            ctx.beginPath();
            ctx.arc(p.x,p.y,p.r,0,Math.PI*2);
            ctx.fillStyle='rgba(139,92,246,.7)';
            ctx.fill();
        });
        // draw connecting lines
        for(let i=0;i<pts.length;i++){
            for(let j=i+1;j<pts.length;j++){
                const dx=pts[i].x-pts[j].x, dy=pts[i].y-pts[j].y;
                const d=Math.sqrt(dx*dx+dy*dy);
                if(d<130){
                    ctx.beginPath();
                    ctx.moveTo(pts[i].x,pts[i].y);
                    ctx.lineTo(pts[j].x,pts[j].y);
                    ctx.strokeStyle=`rgba(99,102,241,${(1-d/130)*.25})`;
                    ctx.lineWidth=.8;
                    ctx.stroke();
                }
            }
        }
        requestAnimationFrame(draw);
    }
    draw();
})();
</script>
""", unsafe_allow_html=True)


# ── Session init ──────────────────────────────────────────────────────────────
if "chatbot" not in st.session_state:
    st.session_state.chatbot = RAGChatbot()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "show_upload" not in st.session_state:
    st.session_state.show_upload = True

bot: RAGChatbot = st.session_state.chatbot


# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">⚡ RAG-Powered Intelligence</div>
    <h1>DocMind</h1>
    <p>Upload your documents and ask anything. Answers grounded in your
    source material with full citations.</p>
</div>
""", unsafe_allow_html=True)

# Status pills
if bot.is_ready:
    st.markdown(f"""
    <div class="status-bar">
        <span class="pill pill-ready"><span class="dot"></span> Ready</span>
        <span class="pill pill-count">📄 {bot.doc_count} chunks indexed</span>
        <span class="pill pill-count">📚 {len(bot.sources)} source(s)</span>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="status-bar">
        <span class="pill pill-waiting"><span class="dot"></span> No documents loaded</span>
    </div>
    """, unsafe_allow_html=True)


# ── Upload section (always visible, collapsible) ──────────────────────────────
with st.expander("📁 Upload Documents & Index", expanded=not bot.is_ready):
    col_file, col_url = st.columns([3, 2], gap="large")

    with col_file:
        st.markdown('<h3>📄 Upload Files</h3>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Drag & drop or browse",
            type=["pdf", "txt", "docx", "doc", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files:
            for f in uploaded_files:
                sz = f.size / 1024
                st.markdown(
                    f'<div style="font-size:.83rem;color:#6366f1;margin:4px 0;">'
                    f'✅ <b>{f.name}</b> <span style="color:#475569">({sz:.0f} KB)</span></div>',
                    unsafe_allow_html=True,
                )

    with col_url:
        st.markdown('<h3>🌐 Web URLs</h3>', unsafe_allow_html=True)
        url_text = st.text_area(
            "One URL per line",
            placeholder="https://example.com/article\nhttps://...",
            height=120,
            label_visibility="collapsed",
        )
        urls = [u.strip() for u in url_text.splitlines() if u.strip()]

    st.markdown("<br>", unsafe_allow_html=True)

    # Action buttons
    bc1, bc2, bc3, _ = st.columns([2, 1.5, 1.5, 3])
    with bc1:
        process_btn = st.button(
            "⚡ Process & Index",
            type="primary",
            use_container_width=True,
            disabled=not (uploaded_files or urls),
        )
    with bc2:
        clear_chat_btn = st.button("🗑 Clear Chat", use_container_width=True)
    with bc3:
        reset_btn = st.button("♻ Full Reset", use_container_width=True)

    if process_btn:
        with st.spinner("⏳ Reading, chunking, embedding…"):
            result = bot.ingest(uploaded_files or [], urls)
        if result["success"]:
            st.success(result["message"])
            st.session_state.show_upload = False
            st.rerun()
        else:
            st.error(result["message"])

    if clear_chat_btn:
        bot.clear_history()
        st.session_state.messages = []
        st.rerun()

    if reset_btn:
        bot.reset()
        st.session_state.messages = []
        st.rerun()

    # Show loaded sources
    if bot.sources:
        st.markdown("---")
        st.markdown('<div style="font-size:.8rem;color:#64748b;letter-spacing:.08em;text-transform:uppercase;margin-bottom:.5rem;">Indexed sources</div>', unsafe_allow_html=True)
        for s in bot.sources:
            name = Path(s).name if "." in Path(s).name else s
            st.markdown(f'<span style="font-size:.82rem;color:#818cf8;margin-right:12px;">📌 {name}</span>', unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)

# ── Welcome screen ────────────────────────────────────────────────────────────
if not bot.is_ready:
    st.markdown("""
    <div class="steps-grid">
        <div class="step-card" style="animation-delay:.05s">
            <div class="step-num">1</div>
            <h4>Upload</h4>
            <p>Add PDF, TXT, DOCX files or paste web URLs above</p>
        </div>
        <div class="step-card" style="animation-delay:.12s">
            <div class="step-num">2</div>
            <h4>Index</h4>
            <p>Click Process & Index — we chunk, embed, and store your docs</p>
        </div>
        <div class="step-card" style="animation-delay:.19s">
            <div class="step-num">3</div>
            <h4>Ask</h4>
            <p>Type any question below and get cited answers instantly</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background:rgba(6,182,212,.06);border:1px solid rgba(6,182,212,.2);
    border-radius:12px;padding:14px 20px;font-size:.85rem;color:#67e8f9;margin-top:1rem;">
    💡 <b>Tip:</b> Upload multiple documents and ask questions across all of them at once.
    Supports PDF · TXT · DOCX · Markdown · Web URLs
    </div>
    """, unsafe_allow_html=True)

# ── Chat interface ────────────────────────────────────────────────────────────
else:
    # Display history
    for msg in st.session_state.messages:
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])
            if role == "assistant" and msg.get("sources"):
                with st.expander(f"📚 {len(msg['sources'])} source chunk(s) used"):
                    for i, src in enumerate(msg["sources"], 1):
                        page   = src["metadata"].get("page", "?")
                        source = src["metadata"].get("source", "unknown")
                        dtype  = src["metadata"].get("doc_type", "")
                        snip   = src["content"][:280].replace("\n", " ")
                        st.markdown(
                            f'<div style="background:rgba(6,9,20,.7);border-left:3px solid #6366f1;'
                            f'border-radius:0 8px 8px 0;padding:10px 14px;margin:5px 0;font-size:.82rem;">'
                            f'<b style="color:#a5b4fc;">📄 {Path(source).name}</b>'
                            f'<span style="color:#475569;margin:0 8px;">·</span>'
                            f'<span style="color:#64748b;">page {page} · {dtype}</span><br>'
                            f'<span style="color:#94a3b8;">{snip}…</span></div>',
                            unsafe_allow_html=True,
                        )

    # Chat input
    if question := st.chat_input("Ask anything about your documents…"):
        # User bubble
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Assistant bubble
        with st.chat_message("assistant"):
            with st.spinner("🧠 Thinking…"):
                result  = bot.chat(question)
                answer  = result["answer"]
                sources = result["sources"]

            st.markdown(answer)

            serialized = []
            if sources:
                with st.expander(f"📚 {len(sources)} source chunk(s) used"):
                    for doc in sources:
                        page   = doc.metadata.get("page", "?")
                        source = doc.metadata.get("source", "unknown")
                        dtype  = doc.metadata.get("doc_type", "")
                        snip   = doc.page_content[:280].replace("\n", " ")
                        st.markdown(
                            f'<div style="background:rgba(6,9,20,.7);border-left:3px solid #6366f1;'
                            f'border-radius:0 8px 8px 0;padding:10px 14px;margin:5px 0;font-size:.82rem;">'
                            f'<b style="color:#a5b4fc;">📄 {Path(source).name}</b>'
                            f'<span style="color:#475569;margin:0 8px;">·</span>'
                            f'<span style="color:#64748b;">page {page} · {dtype}</span><br>'
                            f'<span style="color:#94a3b8;">{snip}…</span></div>',
                            unsafe_allow_html=True,
                        )
                        serialized.append({
                            "metadata": doc.metadata,
                            "content":  doc.page_content,
                        })

        st.session_state.messages.append({
            "role":    "assistant",
            "content": answer,
            "sources": serialized,
        })
        st.rerun()


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
info = bot.provider_info
st.markdown(f"""
<div style="text-align:center;font-size:.75rem;color:#334155;padding:1.5rem 0 .5rem;">
    <span style="color:#6366f1;">●</span>&nbsp;
    DocMind · RAG-Powered · {info['provider']} · {info['model']}
    &nbsp;<span style="color:#6366f1;">●</span>
</div>
""", unsafe_allow_html=True)
