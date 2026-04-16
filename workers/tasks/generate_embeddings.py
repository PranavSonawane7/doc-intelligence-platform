"""
Embedding Generation Task

Generates embeddings for document chunks.
Can be used standalone or as part of document processing.
"""

import asyncio
from typing import List, Optional

from workers.celery_app import celery_app
from ml.embeddings.generator import EmbeddingGenerator
from ml.embeddings.faiss_store import FAISSVectorStore


@celery_app.task(bind=True, max_retries=3)
def generate_embeddings_for_texts(
    self,
    texts: List[str],
    chunk_ids: List[str],
    document_id: str,
    save_to_store: bool = True
):
    """
    Generate embeddings for a list of texts.
    
    Args:
        texts: List of text strings
        chunk_ids: IDs for each chunk
        document_id: Parent document ID
        save_to_store: Whether to save to vector store
    """
    try:
        result = asyncio.run(_generate_embeddings_async(
            texts, chunk_ids, document_id, save_to_store
        ))
        return result
    except Exception as e:
        raise self.retry(exc=e, countdown=30)


async def _generate_embeddings_async(
    texts: List[str],
    chunk_ids: List[str],
    document_id: str,
    save_to_store: bool
) -> dict:
    """Async embedding generation."""
    generator = EmbeddingGenerator()
    
    # Generate embeddings
    results = await generator.generate_embeddings(
        texts=texts,
        chunk_ids=chunk_ids
    )
    
    if save_to_store:
        store = FAISSVectorStore()
        
        embeddings = [r.embedding for r in results]
        
        store.add(
            embeddings=embeddings,
            chunk_ids=chunk_ids,
            document_ids=[document_id] * len(embeddings),
            contents=texts
        )
        store.save()
    
    return {
        "chunks_processed": len(results),
        "document_id": document_id
    }


@celery_app.task
def batch_generate_embeddings(
    documents: List[dict],
    batch_size: int = 10
):
    """
    Batch generate embeddings for multiple documents.
    
    Args:
        documents: List of {'document_id': ..., 'texts': [...], 'chunk_ids': [...]}
        batch_size: Number of documents to process in parallel
    """
    results = []
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        
        for doc in batch:
            result = generate_embeddings_for_texts.delay(
                texts=doc['texts'],
                chunk_ids=doc['chunk_ids'],
                document_id=doc['document_id']
            )
            results.append(result.id)
    
    return {
        "tasks_queued": len(results),
        "task_ids": results
    }


@celery_app.task
def rebuild_vector_store():
    """
    Rebuild the entire vector store from database.
    
    Use when:
    - Vector store corrupted
    - Changing embedding model
    - Major cleanup needed
    """
    asyncio.run(_rebuild_vector_store_async())


async def _rebuild_vector_store_async():
    """Async vector store rebuild."""
    from app.services.database import async_session_maker
    from app.models.document import DocumentChunk
    from sqlalchemy import select
    
    generator = EmbeddingGenerator()
    store = FAISSVectorStore()
    
    # Clear existing store
    # (Would need to implement clear method in FAISSVectorStore)
    
    async with async_session_maker() as session:
        result = await session.execute(select(DocumentChunk))
        chunks = result.scalars().all()
        
        if not chunks:
            return
        
        # Batch process chunks
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            texts = [c.content for c in batch]
            chunk_ids = [c.id for c in batch]
            document_ids = [c.document_id for c in batch]
            
            # Generate embeddings
            results = await generator.generate_embeddings(texts, chunk_ids)
            embeddings = [r.embedding for r in results]
            
            # Add to store
            store.add(
                embeddings=embeddings,
                chunk_ids=chunk_ids,
                document_ids=document_ids,
                contents=texts
            )
        
        store.save()
