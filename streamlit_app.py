"""
RAG Technical Documentation Assistant
Run with: streamlit run streamlit_app.py
"""

import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="RAG Documentation Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Premium CSS Injection ──────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    
    /* Global background gradient */
    .stApp {
        background: linear-gradient(135deg, #0d0e15 0%, #1a1c29 100%);
        color: #e2e8f0;
    }

    /* Sidebar glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(20, 22, 37, 0.65) !important;
        backdrop-filter: blur(16px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Headers */
    h1, h2, h3 {
        background: -webkit-linear-gradient(45deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700 !important;
    }
    
    /* Chat bubbles */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stChatMessage:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Primary buttons */
    [data-testid="baseButton-primary"] {
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 100%) !important;
        border: none !important;
        color: white !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: opacity 0.2s ease !important;
    }
    [data-testid="baseButton-primary"]:hover {
        opacity: 0.9 !important;
    }
    
    /* Feedback buttons (thumbs up/down) */
    .stButton > button {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        color: #94a3b8;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: rgba(255, 255, 255, 0.1);
        border-color: rgba(255, 255, 255, 0.2);
        color: #fff;
    }
    
    /* Inputs */
    .stTextInput > div > div > input, .stTextArea > div > textarea {
        background: rgba(0, 0, 0, 0.2) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border-radius: 8px !important;
    }
    .stTextInput > div > div > input:focus, .stTextArea > div > textarea:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 1px #38bdf8 !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────────────
st.title("📚 Technical Documentation Assistant")
st.markdown("<p style='color: #94a3b8; font-size: 1.1rem; margin-top: -1rem; margin-bottom: 2rem;'>Self-corrective RAG System</p>", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Knowledge Base")
    try:
        resp = requests.get(f"{API_URL}/documents", timeout=5)
        if resp.ok:
            data = resp.json()
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Documents", data["total_documents"])
            with col2:
                st.metric("Chunks", data["total_chunks"])
            
            with st.expander("View Indexed Sources"):
                for doc in data["documents"]:
                    st.markdown(f"**{doc['title']}** <br/><span style='color:#64748b; font-size:0.85em;'>{doc['chunk_count']} vectors</span>", unsafe_allow_html=True)
    except Exception:
        st.error("🔌 Engine disconnected. Please start the backend server.")

    st.markdown("<br/>", unsafe_allow_html=True)
    st.header("📥 Ingest Data")
    uploaded = st.file_uploader(
        "Upload files (.md, .txt, .html)",
        accept_multiple_files=True,
        type=["md", "txt", "html"],
    )
    url_input = st.text_area("Crawl URLs (one per line)")

    if st.button("Ingest Documents", type="primary", use_container_width=True):
        files = [("files", (f.name, f.read(), "text/plain")) for f in uploaded] if uploaded else []
        urls_str = ",".join(u.strip() for u in url_input.strip().split("\n") if u.strip())
        data = {"urls": urls_str}
        try:
            with st.spinner("Processing vectors..."):
                r = requests.post(f"{API_URL}/ingest", files=files or None, data=data, timeout=600)
                if r.ok:
                    result = r.json()
                    st.success(f"Successfully processed {result['ingested']} documents.")
                else:
                    st.error(f"Sync failed: {r.text}")
        except Exception as e:
            st.error(f"Network error: {e}")

# ── Chat interface ────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(msg["question"])
    with st.chat_message("assistant"):
        st.markdown(msg["answer"])
        col1, col2, col3 = st.columns([1, 1, 8])
        if col1.button("👍", key=f"up_{msg['question'][:20]}"):
            requests.post(f"{API_URL}/feedback", json={
                "question": msg["question"],
                "answer": msg["answer"],
                "rating": "thumbs_up",
            })
        if col2.button("👎", key=f"down_{msg['question'][:20]}"):
            requests.post(f"{API_URL}/feedback", json={
                "question": msg["question"],
                "answer": msg["answer"],
                "rating": "thumbs_down",
            })

question = st.chat_input("Query the knowledge base...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing knowledge graph..."):
            payload = {
                "question": question,
                "chat_history": [
                    {"question": h["question"], "answer": h["answer"]}
                    for h in st.session_state.chat_history[-5:]
                ],
            }
            try:
                r = requests.post(f"{API_URL}/query", json=payload, timeout=600)
                if r.ok:
                    result = r.json()
                    answer = result["answer"]
                    st.markdown(answer)
                    
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                    })
                    st.rerun()
                else:
                    st.error(f"API error: {r.text}")
            except Exception as e:
                st.error(f"Network request failed: {e}")
