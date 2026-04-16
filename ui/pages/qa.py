"""
Q&A Chat Page

Chat interface for asking questions about documents:
- Conversational UI
- Source citations
- Document filtering
"""

import streamlit as st
import httpx
import os
from typing import Optional, List

API_URL = os.getenv("API_URL", "http://localhost:8000")


def render_qa_page():
    """Render the Q&A chat page."""
    st.header("💬 Q&A Chat")
    st.markdown("Ask questions about your uploaded documents.")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Sidebar filters
    with st.sidebar:
        st.subheader("Filters")
        
        # Get available documents
        documents = get_documents()
        
        if documents:
            selected_docs = st.multiselect(
                "Filter by documents",
                options=[d["id"] for d in documents],
                format_func=lambda x: next((d["filename"] for d in documents if d["id"] == x), x),
                help="Leave empty to search all documents"
            )
        else:
            selected_docs = []
            st.info("No documents available")
        
        st.markdown("---")
        
        # Settings
        top_k = st.slider("Number of chunks to retrieve", 1, 10, 5)
        
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    # Chat display
    chat_container = st.container()
    
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show sources for assistant messages
                if message["role"] == "assistant" and "sources" in message:
                    if message["sources"]:
                        with st.expander("📚 Sources"):
                            for source in message["sources"]:
                                st.markdown(f"**{source.get('document_id', 'Unknown')}**")
                                st.caption(source.get("content_preview", "")[:200] + "...")
                                st.markdown("---")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = ask_question(
                    prompt,
                    document_ids=selected_docs if selected_docs else None,
                    top_k=top_k
                )
                
                if response:
                    st.markdown(response["answer"])
                    
                    # Show sources
                    if response.get("sources"):
                        with st.expander("📚 Sources"):
                            for source in response["sources"]:
                                st.markdown(f"**Document:** {source.get('document_id', 'Unknown')}")
                                st.caption(source.get("content_preview", "")[:200] + "...")
                                st.caption(f"Relevance: {source.get('relevance_score', 0):.2f}")
                                st.markdown("---")
                    
                    # Store in history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response["answer"],
                        "sources": response.get("sources", [])
                    })
                else:
                    error_msg = "Sorry, I couldn't process your question. Please try again."
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })


def get_documents() -> List[dict]:
    """Get list of available documents."""
    try:
        response = httpx.get(
            f"{API_URL}/api/v1/documents/",
            params={"limit": 100, "status": "completed"},
            timeout=10
        )
        
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    
    return []


def ask_question(
    question: str,
    document_ids: Optional[List[str]] = None,
    top_k: int = 5
) -> Optional[dict]:
    """Send question to API and get response."""
    try:
        payload = {
            "question": question,
            "top_k": top_k,
            "include_sources": True
        }
        
        if document_ids:
            payload["document_ids"] = document_ids
        
        response = httpx.post(
            f"{API_URL}/api/v1/qa/ask",
            json=payload,
            timeout=60
        )
        
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Error: {e}")
    
    return None
