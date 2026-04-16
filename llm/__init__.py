"""
LLM Module - Language Model Integration

This module provides:
- Bosch Azure OpenAI client
- RAG pipeline with LangGraph
- Document summarization
- Q&A agents
"""

from llm.bosch_client import BoschOpenAIClient

__all__ = ["BoschOpenAIClient"]
