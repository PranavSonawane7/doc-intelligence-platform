"""
FAISS Vector Store

Provides efficient similarity search using FAISS:
- Fast approximate nearest neighbor search
- Persistence to disk
- Document metadata storage
- Batch operations

Used for RAG retrieval and semantic search.
"""

import os
import json
import pickle
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import faiss

from app.config import get_settings

settings = get_settings()


@dataclass
class SearchResult:
    """Result from similarity search."""
    chunk_id: str
    document_id: str
    score: float
    content: str
    metadata: Dict[str, Any]


class FAISSVectorStore:
    """
    FAISS-based vector store for document embeddings.
    
    Features:
    - Efficient similarity search with FAISS
    - Metadata storage for chunks
    - Persistence to disk
    - Support for multiple indices
    """
    
    def __init__(
        self,
        index_path: Optional[str] = None,
        dimension: int = 1536,
        index_type: str = "flat"
    ):
        """
        Initialize FAISS vector store.
        
        Args:
            index_path: Path to store/load index (defaults to config)
            dimension: Embedding dimension
            index_type: FAISS index type ('flat', 'ivf', 'hnsw')
        """
        self.index_path = Path(index_path or settings.faiss_index_path)
        self.dimension = dimension
        self.index_type = index_type
        
        # Create storage directory
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        # Paths for persistence
        self.faiss_file = self.index_path / "vectors.faiss"
        self.metadata_file = self.index_path / "metadata.pkl"
        
        # Initialize or load
        if self.faiss_file.exists():
            self._load()
        else:
            self._initialize()
    
    def _initialize(self):
        """Initialize new FAISS index."""
        if self.index_type == "flat":
            # Exact search (best for small-medium datasets)
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product (cosine after normalization)
        elif self.index_type == "ivf":
            # IVF for larger datasets
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        elif self.index_type == "hnsw":
            # HNSW for fast approximate search
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")
        
        # Wrap with IDMap to use custom IDs
        self.index = faiss.IndexIDMap(self.index)
        
        # Metadata storage: id -> chunk metadata
        self.metadata: Dict[int, Dict[str, Any]] = {}
        self.id_counter = 0
    
    def _load(self):
        """Load existing index from disk."""
        self.index = faiss.read_index(str(self.faiss_file))
        
        with open(self.metadata_file, 'rb') as f:
            data = pickle.load(f)
            self.metadata = data['metadata']
            self.id_counter = data['id_counter']
    
    def save(self):
        """Save index to disk."""
        faiss.write_index(self.index, str(self.faiss_file))
        
        with open(self.metadata_file, 'wb') as f:
            pickle.dump({
                'metadata': self.metadata,
                'id_counter': self.id_counter
            }, f)
    
    def add(
        self,
        embeddings: List[np.ndarray],
        chunk_ids: List[str],
        document_ids: List[str],
        contents: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None
    ) -> List[int]:
        """
        Add embeddings to the index.
        
        Args:
            embeddings: List of embedding vectors
            chunk_ids: Unique IDs for each chunk
            document_ids: Document IDs for each chunk
            contents: Text content of each chunk
            metadata_list: Optional metadata for each chunk
            
        Returns:
            List of internal FAISS IDs
        """
        if not embeddings:
            return []
        
        if metadata_list is None:
            metadata_list = [{}] * len(embeddings)
        
        # Convert to numpy array
        vectors = np.array(embeddings, dtype=np.float32)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(vectors)
        
        # Generate internal IDs
        ids = np.array([self.id_counter + i for i in range(len(embeddings))], dtype=np.int64)
        
        # Add to FAISS index
        self.index.add_with_ids(vectors, ids)
        
        # Store metadata
        for i, faiss_id in enumerate(ids):
            self.metadata[int(faiss_id)] = {
                'chunk_id': chunk_ids[i],
                'document_id': document_ids[i],
                'content': contents[i],
                **metadata_list[i]
            }
        
        self.id_counter += len(embeddings)
        
        return ids.tolist()
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None
    ) -> List[SearchResult]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            document_ids: Optional filter by document IDs
            
        Returns:
            List of SearchResult objects
        """
        # Normalize query vector
        query = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query)
        
        # Search more if filtering
        search_k = top_k * 3 if document_ids else top_k
        
        # Perform search
        scores, ids = self.index.search(query, min(search_k, self.index.ntotal))
        
        results = []
        for score, faiss_id in zip(scores[0], ids[0]):
            if faiss_id == -1:  # No more results
                continue
            
            meta = self.metadata.get(int(faiss_id))
            if not meta:
                continue
            
            # Filter by document IDs if specified
            if document_ids and meta['document_id'] not in document_ids:
                continue
            
            results.append(SearchResult(
                chunk_id=meta['chunk_id'],
                document_id=meta['document_id'],
                score=float(score),
                content=meta['content'],
                metadata={k: v for k, v in meta.items() 
                         if k not in ['chunk_id', 'document_id', 'content']}
            ))
            
            if len(results) >= top_k:
                break
        
        return results
    
    def search_batch(
        self,
        query_embeddings: List[np.ndarray],
        top_k: int = 5
    ) -> List[List[SearchResult]]:
        """
        Batch search for multiple queries.
        
        Args:
            query_embeddings: List of query vectors
            top_k: Number of results per query
            
        Returns:
            List of result lists
        """
        queries = np.array(query_embeddings, dtype=np.float32)
        faiss.normalize_L2(queries)
        
        scores, ids = self.index.search(queries, top_k)
        
        all_results = []
        for query_scores, query_ids in zip(scores, ids):
            results = []
            for score, faiss_id in zip(query_scores, query_ids):
                if faiss_id == -1:
                    continue
                
                meta = self.metadata.get(int(faiss_id))
                if meta:
                    results.append(SearchResult(
                        chunk_id=meta['chunk_id'],
                        document_id=meta['document_id'],
                        score=float(score),
                        content=meta['content'],
                        metadata={k: v for k, v in meta.items() 
                                 if k not in ['chunk_id', 'document_id', 'content']}
                    ))
            all_results.append(results)
        
        return all_results
    
    def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks for a document.
        
        Note: FAISS doesn't support efficient deletion.
        This marks entries but requires rebuild for actual removal.
        
        Args:
            document_id: Document ID to delete
            
        Returns:
            Number of chunks deleted
        """
        ids_to_remove = []
        
        for faiss_id, meta in list(self.metadata.items()):
            if meta.get('document_id') == document_id:
                ids_to_remove.append(faiss_id)
                del self.metadata[faiss_id]
        
        if ids_to_remove:
            # Mark as deleted (FAISS doesn't truly delete)
            ids_array = np.array(ids_to_remove, dtype=np.int64)
            self.index.remove_ids(ids_array)
        
        return len(ids_to_remove)
    
    def get_document_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a document."""
        chunks = []
        for faiss_id, meta in self.metadata.items():
            if meta.get('document_id') == document_id:
                chunks.append({
                    'faiss_id': faiss_id,
                    **meta
                })
        return chunks
    
    def rebuild_index(self):
        """
        Rebuild index from current metadata.
        
        Useful after many deletions to reclaim space.
        """
        # Get all current embeddings
        if self.index.ntotal == 0:
            return
        
        # This is a simplified rebuild - full implementation would
        # need to store embeddings separately
        print("Warning: Full rebuild requires embedding storage")
    
    @property
    def total_vectors(self) -> int:
        """Get total number of vectors in index."""
        return self.index.ntotal
    
    @property
    def total_documents(self) -> int:
        """Get number of unique documents."""
        doc_ids = set(m['document_id'] for m in self.metadata.values())
        return len(doc_ids)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        return {
            'total_vectors': self.total_vectors,
            'total_documents': self.total_documents,
            'dimension': self.dimension,
            'index_type': self.index_type,
            'index_path': str(self.index_path)
        }
