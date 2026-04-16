"""
Document Intelligence Platform - Streamlit UI

Main application entry point with page navigation.
"""

import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Document Intelligence Platform",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
    }
    .stButton > button {
        width: 100%;
    }
    .upload-area {
        border: 2px dashed #1f77b4;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main application."""
    # Sidebar navigation
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/document.png", width=80)
        st.title("DocAI Platform")
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            ["🏠 Home", "📤 Upload", "💬 Q&A Chat", "📚 Documents", "📊 Insights"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # API Status
        st.subheader("System Status")
        api_status = check_api_health()
        
        if api_status.get("status") == "healthy":
            st.success("✅ API Connected")
        else:
            st.error("❌ API Disconnected")
        
        st.caption(f"Version: 1.0.0")
    
    # Main content based on selected page
    if page == "🏠 Home":
        show_home_page()
    elif page == "📤 Upload":
        show_upload_page()
    elif page == "💬 Q&A Chat":
        show_qa_page()
    elif page == "📚 Documents":
        show_documents_page()
    elif page == "📊 Insights":
        show_insights_page()


def check_api_health():
    """Check API health status."""
    import httpx
    import os
    
    api_url = os.getenv("API_URL", "http://localhost:8000")
    
    try:
        response = httpx.get(f"{api_url}/health", timeout=5)
        return response.json()
    except Exception:
        return {"status": "unhealthy"}


def show_home_page():
    """Home page with overview."""
    st.markdown('<p class="main-header">📄 Document Intelligence Platform</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload documents, ask questions, get insights, detect anomalies, and auto-summarize - powered by ML and LLM</p>', unsafe_allow_html=True)
    
    # Feature cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        ### 📤 Upload
        Support for PDF, Word, CSV, TXT, and Log files
        """)
    
    with col2:
        st.markdown("""
        ### 💬 Q&A
        Ask questions about your documents using RAG
        """)
    
    with col3:
        st.markdown("""
        ### 🔍 Classify
        Automatic document categorization
        """)
    
    with col4:
        st.markdown("""
        ### ⚠️ Anomalies
        Detect unusual patterns in your data
        """)
    
    st.markdown("---")
    
    # Quick stats
    st.subheader("Quick Stats")
    
    stats = get_system_stats()
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Documents", stats.get("total_documents", 0))
    col2.metric("Processed", stats.get("processed", 0))
    col3.metric("Pending", stats.get("pending", 0))
    col4.metric("Queries", stats.get("total_queries", 0))
    
    st.markdown("---")
    
    # Getting started
    st.subheader("Getting Started")
    st.markdown("""
    1. **Upload** your documents (PDF, Word, CSV, TXT, or Log files)
    2. Wait for **processing** (parsing, embedding, classification)
    3. **Ask questions** about your documents in the Q&A Chat
    4. View **insights** including classification and anomaly detection
    """)


def show_upload_page():
    """Document upload page."""
    from ui.pages.upload import render_upload_page
    render_upload_page()


def show_qa_page():
    """Q&A chat page."""
    from ui.pages.qa import render_qa_page
    render_qa_page()


def show_documents_page():
    """Documents browser page."""
    from ui.pages.documents import render_documents_page
    render_documents_page()


def show_insights_page():
    """Insights dashboard page."""
    from ui.pages.insights import render_insights_page
    render_insights_page()


def get_system_stats():
    """Get system statistics from API."""
    import httpx
    import os
    
    api_url = os.getenv("API_URL", "http://localhost:8000")
    
    try:
        response = httpx.get(f"{api_url}/api/v1/insights/stats", timeout=10)
        if response.status_code == 200:
            data = response.json()
            return {
                "total_documents": data.get("total_documents", 0),
                "processed": data.get("documents_by_status", {}).get("completed", 0),
                "pending": data.get("documents_by_status", {}).get("pending", 0),
                "total_queries": data.get("total_queries", 0)
            }
    except Exception:
        pass
    
    return {"total_documents": 0, "processed": 0, "pending": 0, "total_queries": 0}


if __name__ == "__main__":
    main()
