"""
Insights Dashboard Page

Analytics and insights:
- System statistics
- Classification distribution
- Anomaly summary
- Processing metrics
"""

import streamlit as st
import httpx
import os
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

API_URL = os.getenv("API_URL", "http://localhost:8000")


def render_insights_page():
    """Render the insights dashboard page."""
    st.header("📊 Insights Dashboard")
    st.markdown("Analytics and insights from your document collection.")
    
    # Get stats
    stats = get_system_stats()
    
    if not stats:
        st.info("No data available yet. Upload some documents to see insights!")
        return
    
    # Overview metrics
    st.subheader("Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric(
        "Total Documents",
        stats.get("total_documents", 0),
        help="Total number of uploaded documents"
    )
    
    col2.metric(
        "Processed",
        stats.get("documents_by_status", {}).get("completed", 0),
        help="Successfully processed documents"
    )
    
    col3.metric(
        "Pending",
        stats.get("documents_by_status", {}).get("pending", 0),
        help="Documents awaiting processing"
    )
    
    col4.metric(
        "Anomalies",
        stats.get("anomalies_detected", 0),
        help="Documents with detected anomalies"
    )
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Documents by Type")
        type_data = stats.get("documents_by_type", {})
        
        if type_data:
            fig = px.pie(
                values=list(type_data.values()),
                names=list(type_data.keys()),
                hole=0.4
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No document type data available")
    
    with col2:
        st.subheader("Processing Status")
        status_data = stats.get("documents_by_status", {})
        
        if status_data:
            colors = {
                "completed": "#28a745",
                "processing": "#ffc107",
                "pending": "#17a2b8",
                "failed": "#dc3545"
            }
            
            fig = go.Figure(data=[
                go.Bar(
                    x=list(status_data.keys()),
                    y=list(status_data.values()),
                    marker_color=[colors.get(s, "#6c757d") for s in status_data.keys()]
                )
            ])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No status data available")
    
    st.markdown("---")
    
    # Classification distribution
    st.subheader("Classification Distribution")
    
    classification_data = get_classification_summary()
    
    if classification_data:
        df = pd.DataFrame([
            {"Category": k, "Count": v}
            for k, v in classification_data.items()
        ])
        
        fig = px.bar(
            df,
            x="Category",
            y="Count",
            color="Category",
            text="Count"
        )
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No classification data available. Process some documents to see classifications.")
    
    st.markdown("---")
    
    # Anomaly summary
    st.subheader("Anomaly Detection Summary")
    
    anomaly_data = get_anomaly_summary()
    
    col1, col2, col3 = st.columns(3)
    
    col1.metric("Total Analyzed", anomaly_data.get("total_analyzed", 0))
    col2.metric("Anomalies Found", anomaly_data.get("anomalies_found", 0))
    col3.metric(
        "Anomaly Rate",
        f"{anomaly_data.get('anomaly_rate', 0):.1%}"
    )
    
    # Recent anomalies
    if anomaly_data.get("anomalies_found", 0) > 0:
        with st.expander("View Recent Anomalies"):
            st.markdown("Documents with detected anomalies will be listed here.")
    
    st.markdown("---")
    
    # Query statistics
    st.subheader("Query Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Total Queries", stats.get("total_queries", 0))
    
    with col2:
        st.metric("Avg. Confidence", "N/A")
    
    # Export options
    st.markdown("---")
    st.subheader("Export Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📥 Export Statistics (JSON)"):
            st.download_button(
                label="Download JSON",
                data=str(stats),
                file_name="docai_stats.json",
                mime="application/json"
            )
    
    with col2:
        if st.button("📥 Export Document List (CSV)"):
            docs = get_all_documents()
            if docs:
                df = pd.DataFrame(docs)
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name="documents.csv",
                    mime="text/csv"
                )


def get_system_stats() -> dict:
    """Get system statistics from API."""
    try:
        response = httpx.get(f"{API_URL}/api/v1/insights/stats", timeout=10)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return {}


def get_classification_summary() -> dict:
    """Get classification summary from API."""
    try:
        response = httpx.get(f"{API_URL}/api/v1/insights/classifications/summary", timeout=10)
        if response.status_code == 200:
            return response.json().get("classifications", {})
    except Exception:
        pass
    return {}


def get_anomaly_summary() -> dict:
    """Get anomaly summary from API."""
    try:
        response = httpx.get(f"{API_URL}/api/v1/insights/anomalies/summary", timeout=10)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return {"total_analyzed": 0, "anomalies_found": 0, "anomaly_rate": 0.0}


def get_all_documents() -> list:
    """Get all documents for export."""
    try:
        response = httpx.get(
            f"{API_URL}/api/v1/documents/",
            params={"limit": 1000},
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return []
