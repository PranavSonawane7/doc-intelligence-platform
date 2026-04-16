"""
Embedding Generator

Generates vector embeddings for document chunks using:
- Bosch Azure OpenAI (primary)
- Sentence Transformers (fallback/local)

Features:
- Batch processing for efficiency
- Caching to avoid re-computation
- Multiple model support
"""

import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import hashlib

import numpy as np

from app.config import get_settings
from llm.bosch_client import BoschOpenAIClient

settings = get_settings()


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    chunk_id: str
    embedding: np.ndarray
    model: str
    token_count: int


class EmbeddingGenerator:
    """
    Generates embeddings for text chunks.
    
    Primary: Uses Bosch Azure OpenAI text-embedding-ada-002
    Fallback: sentence-transformers for local generation
    
    Features:
    - Batch processing
    - Token counting
    - Error handling with fallback
    """
    
    EMBEDDING_DIM = 1536  # text-embedding-ada-002 dimension
    LOCAL_MODEL = "all-MiniLM-L6-v2"  # fallback model (384 dim)
    LOCAL_EMBEDDING_DIM = 384
    
    def __init__(
        self,
        use_local: bool = False,
        cache_enabled: bool = True
    ):
        """
        Initialize embedding generator.
        
        Args:
            use_local: Force use of local model (sentence-transformers)
            cache_enabled: Enable embedding caching
        """
        self.use_local = use_local
        self.cache_enabled = cache_enabled
        self._cache: Dict[str, np.ndarray] = {}
        
        if not use_local:
            self.client = BoschOpenAIClient()
            self.model_name = settings.embedding_deployment_name
            self.embedding_dim = self.EMBEDDING_DIM
        else:
            self._init_local_model()
            self.model_name = self.LOCAL_MODEL
            self.embedding_dim = self.LOCAL_EMBEDDING_DIM
    
    def _init_local_model(self):
        """Initialize local sentence-transformers model."""
        from sentence_transformers import SentenceTransformer
        self.local_model = SentenceTransformer(self.LOCAL_MODEL)
    
    async def generate_embeddings(
        self,
        texts: List[str],
        chunk_ids: Optional[List[str]] = None,
        batch_size: int = 16
    ) -> List[EmbeddingResult]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            chunk_ids: Optional IDs for each text (for tracking)
            batch_size: Number of texts per API call
            
        Returns:
            List of EmbeddingResult objects
        """
        if chunk_ids is None:
            chunk_ids = [self._text_hash(t) for t in texts]
        
        results = []
        texts_to_embed = []
        indices_to_embed = []
        
        # Check cache first
        for i, (text, chunk_id) in enumerate(zip(texts, chunk_ids)):
            cache_key = self._cache_key(text)
            
            if self.cache_enabled and cache_key in self._cache:
                results.append(EmbeddingResult(
                    chunk_id=chunk_id,
                    embedding=self._cache[cache_key],
                    model=self.model_name,
                    token_count=0
                ))
            else:
                texts_to_embed.append(text)
                indices_to_embed.append(i)
        
        # Generate embeddings for non-cached texts
        if texts_to_embed:
            if self.use_local:
                embeddings = await self._generate_local(texts_to_embed)
            else:
                embeddings = await self._generate_remote(texts_to_embed, batch_size)
            
            # Add to results and cache
            for idx, embedding in zip(indices_to_embed, embeddings):
                chunk_id = chunk_ids[idx]
                text = texts[idx]
                
                # Cache the embedding
                if self.cache_enabled:
                    self._cache[self._cache_key(text)] = embedding
                
                results.append(EmbeddingResult(
                    chunk_id=chunk_id,
                    embedding=embedding,
                    model=self.model_name,
                    token_count=len(text.split()) // 4  # Rough token estimate
                ))
        
        # Sort results back to original order
        results.sort(key=lambda r: chunk_ids.index(r.chunk_id))
        
        return results
    
    async def generate_embedding(self, text: str, chunk_id: Optional[str] = None) -> EmbeddingResult:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            chunk_id: Optional ID for tracking
            
        Returns:
            EmbeddingResult
        """
        results = await self.generate_embeddings([text], [chunk_id] if chunk_id else None)
        return results[0]
    
    async def _generate_remote(
        self,
        texts: List[str],
        batch_size: int
    ) -> List[np.ndarray]:
        """Generate embeddings using Bosch Azure OpenAI."""
        try:
            response = await self.client.get_embeddings(texts, batch_size)
            return [np.array(e, dtype=np.float32) for e in response.embeddings]
        except Exception as e:
            print(f"Remote embedding failed, falling back to local: {e}")
            # Fallback to local model
            self._init_local_model()
            return await self._generate_local(texts)
    
    async def _generate_local(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings using local sentence-transformers."""
        if not hasattr(self, 'local_model'):
            self._init_local_model()
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self.local_model.encode(texts, convert_to_numpy=True)
        )
        
        return [e.astype(np.float32) for e in embeddings]
    
    def _cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def _text_hash(self, text: str) -> str:
        """Generate unique ID for text."""
        return hashlib.sha256(text.encode()).hexdigest()[:16]
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self.embedding_dim
