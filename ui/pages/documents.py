"""
Documents Browser Page

Browse and manage uploaded documents:
- List view with filtering
- Document details
- Processing status
- Actions (delete, reprocess)
"""

import streamlit as st
import httpx
import os
from datetime import datetime

API_URL = os.getenv("API_URL", "http://localhost:8000")


def render_documents_page():
    """Render the documents browser page."""
    st.header("📚 Documents")
    st.markdown("Browse and manage your uploaded documents.")
    
    # Filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        status_filter = st.selectbox(
            "Status",
            ["All", "Pending", "Processing", "Completed", "Failed"]
        )
    
    with col2:
        type_filter = st.selectbox(
            "File Type",
            ["All", "pdf", "docx", "csv", "xlsx", "txt", "log"]
        )
    
    with col3:
        sort_by = st.selectbox(
            "Sort By",
            ["Newest First", "Oldest First", "Name A-Z", "Name Z-A"]
        )
    
    st.markdown("---")
    
    # Get documents
    documents = get_documents(
        status=status_filter.lower() if status_filter != "All" else None,
        file_type=type_filter if type_filter != "All" else None
    )
    
    if not documents:
        st.info("No documents found. Upload some documents to get started!")
        return
    
    # Sort
    if sort_by == "Oldest First":
        documents = sorted(documents, key=lambda x: x.get("created_at", ""))
    elif sort_by == "Name A-Z":
        documents = sorted(documents, key=lambda x: x.get("filename", "").lower())
    elif sort_by == "Name Z-A":
        documents = sorted(documents, key=lambda x: x.get("filename", "").lower(), reverse=True)
    
    # Display stats
    st.caption(f"Showing {len(documents)} document(s)")
    
    # Document list
    for doc in documents:
        render_document_card(doc)


def render_document_card(doc: dict):
    """Render a document card."""
    with st.container():
        col1, col2, col3, col4, col5 = st.columns([3, 1, 1, 1, 1])
        
        with col1:
            # File icon based on type
            icon = get_file_icon(doc.get("file_type", ""))
            st.markdown(f"### {icon} {doc['filename']}")
        
        with col2:
            st.metric("Size", f"{doc.get('file_size', 0) / 1024:.1f} KB")
        
        with col3:
            status = doc.get("status", "pending")
            status_colors = {
                "completed": "🟢",
                "processing": "🟡",
                "pending": "🔵",
                "failed": "🔴"
            }
            st.markdown(f"**Status:** {status_colors.get(status, '⚪')} {status.title()}")
        
        with col4:
            if doc.get("classification"):
                st.markdown(f"**Type:** {doc['classification']}")
            else:
                st.markdown("**Type:** -")
        
        with col5:
            # Action buttons
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("👁️", key=f"view_{doc['id']}", help="View Details"):
                    show_document_details(doc)
            with col_b:
                if st.button("🗑️", key=f"delete_{doc['id']}", help="Delete"):
                    if delete_document(doc['id']):
                        st.rerun()
        
        st.markdown("---")


def show_document_details(doc: dict):
    """Show document details in a modal."""
    with st.expander(f"📄 Details: {doc['filename']}", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Basic Info**")
            st.text(f"ID: {doc['id']}")
            st.text(f"Type: {doc.get('file_type', 'Unknown')}")
            st.text(f"Size: {doc.get('file_size', 0) / 1024:.1f} KB")
            st.text(f"Status: {doc.get('status', 'Unknown')}")
            
            if doc.get("created_at"):
                created = datetime.fromisoformat(doc["created_at"].replace("Z", "+00:00"))
                st.text(f"Uploaded: {created.strftime('%Y-%m-%d %H:%M')}")
        
        with col2:
            st.markdown("**Processing Results**")
            st.text(f"Words: {doc.get('word_count', '-')}")
            st.text(f"Chunks: {doc.get('chunk_count', '-')}")
            st.text(f"Classification: {doc.get('classification', '-')}")
            st.text(f"Confidence: {doc.get('classification_confidence', '-')}")
            
            if doc.get("is_anomaly"):
                st.warning("⚠️ Anomaly Detected")
        
        if doc.get("summary"):
            st.markdown("**Summary**")
            st.text(doc["summary"])
        
        if doc.get("error_message"):
            st.error(f"Error: {doc['error_message']}")
        
        # Action buttons
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🔄 Reprocess", key=f"reprocess_{doc['id']}"):
                reprocess_document(doc['id'])
        
        with col2:
            if st.button("📝 Summarize", key=f"summarize_{doc['id']}"):
                summarize_document(doc['id'])
        
        with col3:
            if st.button("🔍 View Insights", key=f"insights_{doc['id']}"):
                show_document_insights(doc['id'])


def get_file_icon(file_type: str) -> str:
    """Get icon for file type."""
    icons = {
        "pdf": "📕",
        "docx": "📘",
        "doc": "📘",
        "csv": "📊",
        "xlsx": "📊",
        "xls": "📊",
        "txt": "📄",
        "log": "📋"
    }
    return icons.get(file_type, "📄")


def get_documents(status: str = None, file_type: str = None) -> list:
    """Get documents from API."""
    try:
        params = {"limit": 100}
        if status:
            params["status"] = status
        if file_type:
            params["file_type"] = file_type
        
        response = httpx.get(
            f"{API_URL}/api/v1/documents/",
            params=params,
            timeout=10
        )
        
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Error loading documents: {e}")
    
    return []


def delete_document(doc_id: str) -> bool:
    """Delete a document."""
    try:
        response = httpx.delete(f"{API_URL}/api/v1/documents/{doc_id}", timeout=10)
        if response.status_code == 200:
            st.success("Document deleted")
            return True
        else:
            st.error("Failed to delete document")
    except Exception as e:
        st.error(f"Error: {e}")
    return False


def reprocess_document(doc_id: str):
    """Trigger document reprocessing."""
    try:
        response = httpx.post(f"{API_URL}/api/v1/documents/{doc_id}/reprocess", timeout=10)
        if response.status_code == 200:
            st.success("Document queued for reprocessing")
        else:
            st.error("Failed to reprocess document")
    except Exception as e:
        st.error(f"Error: {e}")


def summarize_document(doc_id: str):
    """Generate document summary."""
    try:
        with st.spinner("Generating summary..."):
            response = httpx.post(
                f"{API_URL}/api/v1/qa/summarize/{doc_id}",
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                st.markdown("**Summary:**")
                st.write(result.get("summary", "No summary available"))
            else:
                st.error("Failed to generate summary")
    except Exception as e:
        st.error(f"Error: {e}")


def show_document_insights(doc_id: str):
    """Show document insights."""
    try:
        response = httpx.get(f"{API_URL}/api/v1/insights/document/{doc_id}", timeout=10)
        
        if response.status_code == 200:
            insights = response.json()
            
            st.markdown("**Insights:**")
            
            # Classification
            if insights.get("classification"):
                cls = insights["classification"]
                st.markdown(f"- **Category:** {cls.get('predicted_class', '-')} ({cls.get('confidence', 0):.1%})")
            
            # Anomaly
            if insights.get("anomaly"):
                anom = insights["anomaly"]
                if anom.get("is_anomaly"):
                    st.warning(f"⚠️ Anomaly detected (score: {anom.get('anomaly_score', 0):.2f})")
            
            # Stats
            st.markdown(f"- **Words:** {insights.get('word_count', 0)}")
            st.markdown(f"- **Chunks:** {insights.get('chunk_count', 0)}")
        else:
            st.error("Failed to load insights")
    except Exception as e:
        st.error(f"Error: {e}")
