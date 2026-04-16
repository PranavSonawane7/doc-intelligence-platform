"""
Upload Page

Document upload functionality with:
- Drag and drop support
- Multiple file upload
- Progress tracking
- Processing status
"""

import streamlit as st
import httpx
import os
from typing import List

API_URL = os.getenv("API_URL", "http://localhost:8000")


def render_upload_page():
    """Render the upload page."""
    st.header("📤 Upload Documents")
    st.markdown("Upload your documents to analyze, classify, and query them.")
    
    # Upload area
    st.markdown("### Select Files")
    
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=["pdf", "docx", "doc", "csv", "xlsx", "txt", "log"],
        accept_multiple_files=True,
        help="Supported formats: PDF, Word, CSV, Excel, TXT, Log"
    )
    
    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) selected**")
        
        # Show file list
        for file in uploaded_files:
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.text(f"📄 {file.name}")
            with col2:
                st.text(f"{file.size / 1024:.1f} KB")
            with col3:
                file_ext = file.name.split(".")[-1].upper()
                st.text(file_ext)
        
        st.markdown("---")
        
        # Upload button
        if st.button("🚀 Upload All Files", type="primary"):
            upload_files(uploaded_files)
    
    # Recent uploads
    st.markdown("---")
    st.subheader("Recent Uploads")
    
    show_recent_uploads()


def upload_files(files: List):
    """Upload files to the API."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    results = []
    
    for i, file in enumerate(files):
        status_text.text(f"Uploading {file.name}...")
        
        try:
            response = httpx.post(
                f"{API_URL}/api/v1/documents/upload",
                files={"file": (file.name, file.getvalue(), file.type)},
                timeout=60
            )
            
            if response.status_code == 200:
                results.append({"file": file.name, "status": "success", "data": response.json()})
            else:
                results.append({"file": file.name, "status": "error", "error": response.text})
        except Exception as e:
            results.append({"file": file.name, "status": "error", "error": str(e)})
        
        progress_bar.progress((i + 1) / len(files))
    
    status_text.empty()
    progress_bar.empty()
    
    # Show results
    success_count = sum(1 for r in results if r["status"] == "success")
    error_count = len(results) - success_count
    
    if success_count > 0:
        st.success(f"✅ Successfully uploaded {success_count} file(s)")
    
    if error_count > 0:
        st.error(f"❌ Failed to upload {error_count} file(s)")
        
        with st.expander("View Errors"):
            for r in results:
                if r["status"] == "error":
                    st.error(f"{r['file']}: {r['error']}")


def show_recent_uploads():
    """Show recently uploaded documents."""
    try:
        response = httpx.get(
            f"{API_URL}/api/v1/documents/",
            params={"limit": 10},
            timeout=10
        )
        
        if response.status_code == 200:
            documents = response.json()
            
            if not documents:
                st.info("No documents uploaded yet.")
                return
            
            for doc in documents:
                col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
                
                with col1:
                    st.text(f"📄 {doc['filename']}")
                with col2:
                    st.text(f"{doc['file_size'] / 1024:.1f} KB")
                with col3:
                    status = doc['status']
                    if status == "completed":
                        st.success("✅ Done")
                    elif status == "processing":
                        st.warning("⏳ Processing")
                    elif status == "failed":
                        st.error("❌ Failed")
                    else:
                        st.info("📥 Pending")
                with col4:
                    if st.button("🗑️", key=f"del_{doc['id']}"):
                        delete_document(doc['id'])
                        st.rerun()
        else:
            st.error("Failed to load documents")
    except Exception as e:
        st.error(f"Error connecting to API: {e}")


def delete_document(doc_id: str):
    """Delete a document."""
    try:
        response = httpx.delete(f"{API_URL}/api/v1/documents/{doc_id}", timeout=10)
        if response.status_code == 200:
            st.success("Document deleted")
        else:
            st.error("Failed to delete document")
    except Exception as e:
        st.error(f"Error: {e}")
