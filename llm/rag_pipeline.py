"""
RAG Pipeline

Retrieval-Augmented Generation pipeline for document Q&A.

Components:
1. Query embedding generation
2. Similarity search in FAISS
3. Context building from retrieved chunks
4. LLM generation with context
5. Source citation
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import time

import numpy as np

from llm.bosch_client import BoschOpenAIClient
from ml.embeddings.generator import EmbeddingGenerator
from ml.embeddings.faiss_store import FAISSVectorStore, SearchResult
from app.config import get_settings

settings = get_settings()


@dataclass
class RAGContext:
    """Context retrieved for RAG."""
    chunks: List[SearchResult]
    context_text: str
    total_tokens_estimate: int


@dataclass
class RAGResponse:
    """Complete RAG response."""
    answer: str
    sources: List[Dict[str, Any]]
    context: RAGContext
    query: str
    confidence: float
    processing_time_ms: int
    model: str


class RAGPipeline:
    """
    Retrieval-Augmented Generation Pipeline.
    
    Workflow:
    1. Generate query embedding
    2. Search FAISS for relevant chunks
    3. Build context from chunks
    4. Generate answer with LLM
    5. Extract and return sources
    """
    
    SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided document context.

Instructions:
- Answer ONLY based on the provided context
- If the context doesn't contain relevant information, say "I don't have enough information to answer that question based on the provided documents."
- Be concise but thorough
- Cite specific parts of the documents when relevant
- If asked about specific numbers or facts, quote them exactly from the context

Context from documents:
{context}
"""
    
    def __init__(
        self,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        vector_store: Optional[FAISSVectorStore] = None,
        llm_client: Optional[BoschOpenAIClient] = None
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            embedding_generator: Embedding generator instance
            vector_store: FAISS vector store instance
            llm_client: Bosch OpenAI client instance
        """
        self.embedding_generator = embedding_generator or EmbeddingGenerator()
        self.vector_store = vector_store or FAISSVectorStore()
        self.llm_client = llm_client or BoschOpenAIClient()
    
    async def query(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        temperature: float = 0.3,
        max_tokens: int = 1000
    ) -> RAGResponse:
        """
        Process a question using RAG.
        
        Args:
            question: User's question
            top_k: Number of chunks to retrieve
            document_ids: Optional filter by document IDs
            temperature: LLM temperature
            max_tokens: Max response tokens
            
        Returns:
            RAGResponse with answer and sources
        """
        start_time = time.time()
        
        # Step 1: Generate query embedding
        query_embedding = await self._embed_query(question)
        
        # Step 2: Retrieve relevant chunks
        context = await self._retrieve_context(
            query_embedding, top_k, document_ids
        )
        
        # Step 3: Generate answer
        answer = await self._generate_answer(
            question, context, temperature, max_tokens
        )
        
        # Step 4: Calculate confidence based on retrieval scores
        confidence = self._calculate_confidence(context.chunks)
        
        # Step 5: Format sources
        sources = self._format_sources(context.chunks)
        
        processing_time = int((time.time() - start_time) * 1000)
        
        return RAGResponse(
            answer=answer,
            sources=sources,
            context=context,
            query=question,
            confidence=confidence,
            processing_time_ms=processing_time,
            model=settings.chat_deployment_name
        )
    
    async def _embed_query(self, question: str) -> np.ndarray:
        """Generate embedding for query."""
        result = await self.embedding_generator.generate_embedding(question)
        return result.embedding
    
    async def _retrieve_context(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        document_ids: Optional[List[str]]
    ) -> RAGContext:
        """Retrieve relevant chunks from vector store."""
        chunks = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids
        )
        
        # Build context text
        context_parts = []
        for i, chunk in enumerate(chunks):
            context_parts.append(
                f"[Document: {chunk.document_id}, Chunk {i+1}]\n{chunk.content}"
            )
        
        context_text = "\n\n---\n\n".join(context_parts)
        
        # Estimate tokens (rough: 4 chars per token)
        tokens_estimate = len(context_text) // 4
        
        return RAGContext(
            chunks=chunks,
            context_text=context_text,
            total_tokens_estimate=tokens_estimate
        )
    
    async def _generate_answer(
        self,
        question: str,
        context: RAGContext,
        temperature: float,
        max_tokens: int
    ) -> str:
        """Generate answer using LLM."""
        if not context.chunks:
            return "I don't have any documents to answer this question. Please upload some documents first."
        
        # Build system prompt with context
        system_prompt = self.SYSTEM_PROMPT.format(context=context.context_text)
        
        # Call LLM
        response = await self.llm_client.chat(
            messages=[{"role": "user", "content": question}],
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.content
    
    def _calculate_confidence(self, chunks: List[SearchResult]) -> float:
        """
        Calculate confidence score based on retrieval results.
        
        Uses average similarity score of top chunks.
        """
        if not chunks:
            return 0.0
        
        # Average of top chunk scores (already normalized 0-1)
        avg_score = sum(c.score for c in chunks) / len(chunks)
        return min(1.0, max(0.0, avg_score))
    
    def _format_sources(self, chunks: List[SearchResult]) -> List[Dict[str, Any]]:
        """Format chunks as source citations."""
        sources = []
        
        for chunk in chunks:
            sources.append({
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "content_preview": chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content,
                "relevance_score": chunk.score,
                "metadata": chunk.metadata
            })
        
        return sources
    
    async def query_stream(
        self,
        question: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        temperature: float = 0.3,
        max_tokens: int = 1000
    ):
        """
        Stream RAG response for real-time output.
        
        Yields answer chunks as they're generated.
        """
        # Get context first
        query_embedding = await self._embed_query(question)
        context = await self._retrieve_context(
            query_embedding, top_k, document_ids
        )
        
        if not context.chunks:
            yield "I don't have any documents to answer this question. Please upload some documents first."
            return
        
        system_prompt = self.SYSTEM_PROMPT.format(context=context.context_text)
        
        # Stream response
        async for chunk in self.llm_client.chat_stream(
            messages=[{"role": "user", "content": question}],
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens
        ):
            yield chunk
