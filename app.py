import streamlit as st
import time
from sentence_transformers import SentenceTransformer
from services.firewall_service import get_firewall_service
from config.settings import APP_TITLE, APP_ICON
from utils.logger import logger

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="LLM Hallucination Firewall",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS — Dark theme with modern styling
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0d1b2a 100%);
        border: 1px solid rgba(100, 120, 255, 0.15);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    .main-header h1 {
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    /* Verdict Banner */
    .verdict-banner {
        padding: 1.2rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-left: 6px solid transparent;
    }
    .verdict-allow { background: rgba(34, 197, 94, 0.1); border-color: #22c55e; color: #4ade80; }
    .verdict-warn { background: rgba(245, 158, 11, 0.1); border-color: #f59e0b; color: #facc15; }
    .verdict-block { background: rgba(239, 68, 68, 0.1); border-color: #ef4444; color: #f87171; }
    
    .verdict-title { font-size: 1.4rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.1em; }
    .verdict-score { font-size: 1.1rem; font-weight: 600; opacity: 0.9; }

    /* Cards */
    .response-card {
        background: linear-gradient(145deg, #0f172a, #1e293b);
        border: 1px solid rgba(100, 120, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .response-card h3 {
        color: #60a5fa;
        font-size: 1rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .response-card .content {
        color: #e2e8f0;
        line-height: 1.7;
        font-size: 0.95rem;
    }

    /* Claims */
    .claim-item {
        background: rgba(15, 23, 42, 0.6);
        border-left: 3px solid #60a5fa;
        border-radius: 0 8px 8px 0;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
    }
    .claim-item.numerical { border-left-color: #f59e0b; }
    .claim-item.temporal { border-left-color: #a78bfa; }
    .claim-item.opinion { border-left-color: #6b7280; }
    .claim-item.definition { border-left-color: #34d399; }

    .claim-text {
        color: #e2e8f0;
        font-size: 0.9rem;
        line-height: 1.5;
        font-weight: 500;
    }
    .claim-badge {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        margin-right: 0.5rem;
    }
    .badge-factual { background: rgba(96, 165, 250, 0.2); color: #60a5fa; }
    .badge-numerical { background: rgba(245, 158, 11, 0.2); color: #f59e0b; }
    .badge-temporal { background: rgba(167, 139, 250, 0.2); color: #a78bfa; }
    .badge-opinion { background: rgba(107, 114, 128, 0.2); color: #9ca3af; }
    .badge-definition { background: rgba(52, 211, 153, 0.2); color: #34d399; }

    .status-badge {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        margin-left: 0.5rem;
    }
    .status-true { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(74, 222, 128, 0.2); }
    .status-low { background: rgba(234, 179, 8, 0.2); color: #facc15; border: 1px solid rgba(250, 204, 21, 0.2); }
    .status-none { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.2); }
    .status-skipped { background: rgba(107, 114, 128, 0.2); color: #9ca3af; border: 1px solid rgba(156, 163, 175, 0.2); }

    .evidence-box {
        background: rgba(0, 0, 0, 0.2);
        border: 1px dashed rgba(100, 120, 255, 0.2);
        border-radius: 6px;
        padding: 0.6rem 0.8rem;
        margin-top: 0.6rem;
        font-size: 0.8rem;
        color: #94a3b8;
    }
    .evidence-label {
        font-weight: 600;
        color: #60a5fa;
        font-size: 0.7rem;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }

    .source-tag {
        font-size: 0.65rem;
        color: #64748b;
        float: right;
        margin-top: 0.2rem;
    }

    /* Stats bar */
    .stats-bar {
        display: flex;
        gap: 1.5rem;
        margin: 1rem 0;
        flex-wrap: wrap;
    }
    .stat-item {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(100, 120, 255, 0.1);
        border-radius: 8px;
        padding: 0.6rem 1rem;
        text-align: center;
        min-width: 100px;
    }
    .stat-value {
        color: #60a5fa;
        font-size: 1.3rem;
        font-weight: 700;
    }
    .stat-label {
        color: #64748b;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Pipeline progress */
    .pipeline-step {
        display: inline-block;
        padding: 0.4rem 0.8rem;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 500;
        margin-right: 0.5rem;
    }
    .step-done { background: rgba(34, 197, 94, 0.15); color: #22c55e; }
    .step-active { background: rgba(245, 158, 11, 0.15); color: #f59e0b; }
    .step-pending { background: rgba(107, 114, 128, 0.1); color: #6b7280; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a, #1e293b);
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown(f"""
<div class="main-header">
    <h1>🛡️ LLM Hallucination Firewall</h1>
    <p>Intercept · Extract · Verify — Production Grade v1.1.0</p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
# ──────────────────────────────────────────────
# Initialize Resources (cached)
# ──────────────────────────────────────────────
@st.cache_resource
def load_firewall_service():
    """Initialize the singleton firewall service (cached)."""
    with st.spinner("Initializing AI Services..."):
        try:
            # Sentence Transformer is loaded once inside the service
            model = SentenceTransformer('all-MiniLM-L6-v2')
            return get_firewall_service(embed_model=model)
        except Exception as e:
            logger.error(f"UI Resource loading failed: {e}")
            return None

service = load_firewall_service()

# ──────────────────────────────────────────────
# Sidebar - Configuration & Key Management
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")
    
    # Handle API Key
    api_key_input = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Enter your key...",
        help="Get a free key at aistudio.google.com/apikey"
    )
    
    if api_key_input:
        if service:
            service.reconfigure_llm(api_key_input)
            st.success("API Key applied!")
    
    st.markdown("---")
    st.markdown("**Model:** `gemini-2.0-flash`")
    st.markdown("**Embeddings:** `all-MiniLM-L6-v2`")
    
    # Check status
    if service and service.is_llm_configured():
        st.markdown("**Status:** `🟢 Ready`")
    else:
        st.markdown("**Status:** `🔴 API Key Required`")

    st.markdown("---")
    st.markdown("### 📊 Pipeline Status")
    st.markdown("""
    - ✅ Service Layer
    - ✅ FastAPI Backend
    - ✅ Structured Logging
    - ✅ Claim Tracking
    - ✅ Decision Engine
    """)
    st.markdown("---")
    st.markdown(
        "<div style='color: #64748b; font-size: 0.75rem; text-align: center;'>"
        "LLM Hallucination Firewall v1.1.0</div>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────
# Main Input
# ──────────────────────────────────────────────
col1, col2 = st.columns([4, 1])
with col1:
    user_query = st.text_input(
        "Ask a question",
        placeholder="e.g., When was the Eiffel Tower built and how tall is it?",
        label_visibility="collapsed",
    )
with col2:
    # Disable button if key is missing
    is_ready = service and service.is_llm_configured()
    submit = st.button(
        "🛡️ PROTECT", 
        use_container_width=True, 
        type="primary",
        disabled=not is_ready
    )

if not is_ready:
    st.info("👋 **Welcome!** To get started, please add your **Gemini API Key** in the sidebar.")
    st.markdown("""
    1. Visit [Google AI Studio](https://aistudio.google.com/apikey) to get a free key.
    2. Paste it into the sidebar.
    3. The firewall will be ready to protect your queries.
    """)


# ──────────────────────────────────────────────
# Processing Pipeline
# ──────────────────────────────────────────────
if submit and user_query.strip():

    # --- Pipeline UI Feedback ---
    pipeline_placeholder = st.empty()
    pipeline_placeholder.markdown(
        '<span class="pipeline-step step-active">⏳ Analyzing Pipeline</span>',
        unsafe_allow_html=True,
    )

    with st.spinner("Firewall Processing..."):
        try:
            # CALLING THE REFACTORED SERVICE
            result = service.process_query(user_query)
        except Exception as e:
            st.error(f"Critical System Error: {e}")
            logger.exception("UI Pipeline failure")
            st.stop()

    # --- Pipeline Complete ---
    pipeline_placeholder.empty()

    # --- Verdict Banner ---
    v_class = f"verdict-{result.verdict.lower()}"
    st.markdown(f"""
    <div class="verdict-banner {v_class}">
        <span class="verdict-title">{result.verdict}ED</span>
        <span class="verdict-score">Confidence Score: {result.confidence_score:.2f}</span>
    </div>
    """, unsafe_allow_html=True)

    # --- Stats Bar ---
    stats_html = f"""
    <div class="stats-bar">
        <div class="stat-item">
            <div class="stat-value">{len(result.claims)}</div>
            <div class="stat-label">Total Claims</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{len([c for c in result.claims if c.status == 'LIKELY TRUE'])}</div>
            <div class="stat-label">Grounded</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">{result.latency_ms:.0f}ms</div>
            <div class="stat-label">Latency</div>
        </div>
    </div>
    """
    st.markdown(stats_html, unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        # --- Display LLM Response ---
        st.markdown(f"""
        <div class="response-card">
            <h3>📄 Raw Model Output</h3>
            <div class="content">{result.llm_response}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        # --- Decision Explanation ---
        st.markdown(f"""
        <div class="response-card">
            <h3>ℹ️ Firewall Reasoning</h3>
            <div class="content" style="font-size: 0.85rem;">{result.explanation}</div>
        </div>
        """, unsafe_allow_html=True)

    # --- Display Verified Claims ---
    st.markdown(f"""
    <div class="response-card">
        <h3>🔍 Claim Breakdown</h3>
    """, unsafe_allow_html=True)

    # Icon mapping
    icon_map = {
        "LIKELY TRUE": "✅",
        "LOW EVIDENCE": "⚠️",
        "NO EVIDENCE": "❌",
        "SKIPPED": "⚪"
    }

    for claim in result.claims:
        badge_class = f"badge-{claim.category}"
        item_class = f"claim-item {claim.category}"
        
        status_class = ""
        if claim.status == "LIKELY TRUE": status_class = "status-true"
        elif claim.status == "LOW EVIDENCE": status_class = "status-low"
        elif claim.status == "NO EVIDENCE": status_class = "status-none"
        elif claim.status == "SKIPPED": status_class = "status-skipped"
        
        st.markdown(f"""
        <div class="{item_class}">
            <span class="claim-badge {badge_class}">{claim.category}</span>
            <span class="claim-text">{icon_map.get(claim.status, "")} {claim.claim}</span>
            <span class="status-badge {status_class}">{claim.status}</span>
            {f'<span style="font-size:0.7rem; color:#64748b; margin-left:10px;">Sim: {claim.similarity_score:.2f}</span>' if claim.status not in ["SKIPPED", "NO EVIDENCE"] else ""}
            
            {f'''
            <div class="evidence-box">
                <div class="evidence-label">Reference Material</div>
                {claim.evidence if claim.evidence else "No external grounding available for this claim."}
            </div>
            ''' if claim.status != "SKIPPED" else ""}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # --- Raw JSON ---
    with st.expander("🔧 Developer Inspection (v1.1.0 JSON Output)"):
        st.json(result.dict())

elif submit:
    st.warning("Please enter a question first.")
