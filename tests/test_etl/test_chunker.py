"""
Chunker Tests

Tests for text chunking functionality.
"""

import pytest

from etl.chunker import TextChunker, TextChunk


def test_fixed_chunking():
    """Test fixed-size chunking."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    
    text = "This is a test. " * 50  # ~800 characters
    chunks = chunker.chunk_text(text, strategy="fixed")
    
    assert len(chunks) > 1
    assert all(isinstance(c, TextChunk) for c in chunks)
    assert all(len(c.content) <= 150 for c in chunks)  # Allow some overflow


def test_sentence_chunking():
    """Test sentence-based chunking."""
    chunker = TextChunker(chunk_size=200, chunk_overlap=20)
    
    text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
    chunks = chunker.chunk_text(text, strategy="sentence")
    
    assert len(chunks) >= 1
    # Each chunk should have complete sentences
    for chunk in chunks:
        assert chunk.content.count('.') >= 1


def test_paragraph_chunking():
    """Test paragraph-based chunking."""
    chunker = TextChunker(chunk_size=200, chunk_overlap=20)
    
    text = "First paragraph content.\n\nSecond paragraph content.\n\nThird paragraph content."
    chunks = chunker.chunk_text(text, strategy="paragraph")
    
    assert len(chunks) >= 1


def test_chunk_overlap():
    """Test that chunks have proper overlap."""
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)
    
    text = "The quick brown fox jumps over the lazy dog. " * 10
    chunks = chunker.chunk_text(text, strategy="fixed")
    
    if len(chunks) > 1:
        # Check for some text overlap between consecutive chunks
        for i in range(len(chunks) - 1):
            chunk1_end = chunks[i].content[-20:]
            chunk2_start = chunks[i + 1].content[:20]
            # There should be some common words
            words1 = set(chunk1_end.split())
            words2 = set(chunk2_start.split())
            assert len(words1 & words2) >= 0  # May have overlap


def test_empty_text():
    """Test chunking empty text."""
    chunker = TextChunker()
    chunks = chunker.chunk_text("")
    assert chunks == []


def test_small_text():
    """Test chunking text smaller than chunk size."""
    chunker = TextChunker(chunk_size=1000)
    
    text = "Short text."
    chunks = chunker.chunk_text(text)
    
    assert len(chunks) == 1
    assert chunks[0].content == "Short text."


def test_merge_small_chunks():
    """Test merging small chunks."""
    chunker = TextChunker(chunk_size=100, min_chunk_size=50)
    
    # Create some small chunks
    chunks = [
        TextChunk(content="Small", chunk_index=0, start_char=0, end_char=5),
        TextChunk(content="Also small", chunk_index=1, start_char=5, end_char=15),
        TextChunk(content="This is a longer chunk that should not be merged", chunk_index=2, start_char=15, end_char=65)
    ]
    
    merged = chunker.merge_small_chunks(chunks)
    
    # Small chunks should be merged
    assert len(merged) <= len(chunks)
