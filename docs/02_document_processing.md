# Document Processing (ETL) - Deep Dive

## Overview

The ETL (Extract, Transform, Load) layer handles parsing documents of various formats and preparing them for AI processing. This is a critical component as the quality of text extraction directly impacts downstream ML and RAG performance.

## Supported Formats

| Format | Parser | Library | Features |
|--------|--------|---------|----------|
| PDF | `PDFParser` | PyMuPDF | Text, tables, images, metadata |
| Word | `DocxParser` | python-docx | Paragraphs, tables, headers |
| CSV/Excel | `CSVParser` | pandas | Structured data, auto-delimiter |
| Text | `TextParser` | Built-in | Encoding detection, sections |
| Logs | `LogParser` | Custom regex | Timestamps, levels, patterns |

## How Document Parsing Works

### PDF Parsing (`etl/parsers/pdf_parser.py`)

**Library:** PyMuPDF (fitz) - chosen for speed and accuracy

```python
# The parsing process:
1. Open PDF from bytes (no file needed)
2. Iterate through pages
3. Extract text with layout preservation
4. Collect page metadata (dimensions)
5. Extract document metadata (author, title)
```

**Key Method:**
```python
async def parse(self, content: bytes, filename: str) -> ParsedDocument:
    doc = fitz.open(stream=content, filetype="pdf")
    
    for page in doc:
        text = page.get_text("text")  # Layout-preserving extraction
        # Clean and store text
```

**Why PyMuPDF?**
- Fast C++ backend
- Handles complex layouts
- Supports scanned PDFs (with OCR)
- Memory efficient with streaming

### Word Parsing (`etl/parsers/docx_parser.py`)

**Library:** python-docx

```python
# The parsing process:
1. Open .docx from bytes (ZIP format internally)
2. Extract paragraphs
3. Extract tables (converted to text)
4. Get headers/footers
5. Read document properties
```

**Key Feature:** Table extraction
```python
def _extract_table_text(self, table) -> str:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        rows.append("\t".join(cells))
    return "\n".join(rows)
```

### CSV Parsing (`etl/parsers/csv_parser.py`)

**Library:** pandas - the standard for data manipulation

```python
# The parsing process:
1. Auto-detect delimiter (comma, semicolon, tab)
2. Read into DataFrame
3. Handle multiple sheets (Excel)
4. Convert to text representation
5. Calculate column statistics
```

**Smart Delimiter Detection:**
```python
def _read_csv(self, content: bytes) -> pd.DataFrame:
    for delimiter in [',', ';', '\t', '|']:
        try:
            df = pd.read_csv(io.BytesIO(content), delimiter=delimiter)
            if len(df.columns) > 1:
                return df
        except:
            continue
```

### Log Parsing (`etl/parsers/log_parser.py`)

**Custom Implementation** - handles common log formats

**Supported Formats:**
- Apache/Nginx access logs
- Syslog
- JSON logs
- Generic timestamped logs

**Pattern Matching:**
```python
PATTERNS = {
    "apache": re.compile(
        r'^(?P<ip>\S+) \S+ \S+ \[(?P<timestamp>[^\]]+)\] '
        r'"(?P<method>\S+) (?P<url>\S+) \S+" (?P<status>\d+)'
    ),
    "generic": re.compile(
        r'^(?P<timestamp>\d{4}[-/]\d{2}[-/]\d{2}[T\s]\d{2}:\d{2}:\d{2})'
        r'\s*(?P<level>DEBUG|INFO|WARN|ERROR)?\s*(?P<message>.+)$'
    )
}
```

**Log Analysis Output:**
```python
{
    "log_format": "apache",
    "total_entries": 1000,
    "level_distribution": {"INFO": 800, "ERROR": 200},
    "time_range": {"start": "...", "end": "..."}
}
```

## Text Chunking (`etl/chunker.py`)

### Why Chunking?

1. **Embedding models have token limits** - text-embedding-ada-002 has 8191 tokens
2. **Smaller chunks = more precise retrieval** - RAG works better with focused chunks
3. **Overlap preserves context** - sentences split across chunks stay connected

### Chunking Strategies

**1. Fixed Size Chunking**
```python
def _chunk_fixed(self, text: str) -> List[TextChunk]:
    # Split at word boundaries every ~512 characters
    # Add 50 character overlap
```
- Simple and predictable
- Good for uniform documents

**2. Sentence-Based Chunking**
```python
def _chunk_by_sentence(self, text: str) -> List[TextChunk]:
    sentences = self._split_sentences(text)
    # Group sentences until chunk_size reached
    # Maintain 2-sentence overlap
```
- Preserves complete sentences
- Better for Q&A applications

**3. Paragraph-Based Chunking**
```python
def _chunk_by_paragraph(self, text: str) -> List[TextChunk]:
    paragraphs = re.split(r'\n\s*\n', text)
    # Group paragraphs
    # Fall back to sentence for long paragraphs
```
- Respects document structure
- Best for reports and articles

**4. Semantic Chunking (Default)**
```python
def _chunk_semantic(self, text: str) -> List[TextChunk]:
    # Combine paragraph and sentence strategies
    # Automatically detect document structure
```
- Smart hybrid approach
- Adapts to document type

### Chunk Parameters

```python
chunker = TextChunker(
    chunk_size=512,      # Target characters per chunk
    chunk_overlap=50,    # Overlap between chunks
    min_chunk_size=100   # Minimum chunk size
)
```

**Why these defaults?**
- 512 chars ≈ 128 tokens (well under limits)
- 50 char overlap captures sentence boundaries
- 100 min prevents tiny chunks

## The Processing Pipeline (`etl/pipeline.py`)

### DocumentProcessor Class

Orchestrates the complete processing flow:

```python
processor = DocumentProcessor(
    chunk_size=512,
    chunk_overlap=50,
    chunk_strategy="semantic"
)

result = await processor.process(
    content=file_bytes,
    filename="report.pdf",
    document_id="abc123"
)
```

### Output Structure

```python
@dataclass
class ProcessedDocument:
    document_id: str
    filename: str
    file_type: str
    file_size: int
    
    full_text: str           # Complete extracted text
    chunks: List[TextChunk]  # Ready for embedding
    
    word_count: int
    char_count: int
    chunk_count: int
    page_count: int
    
    title: Optional[str]     # From document metadata
    author: Optional[str]
    metadata: Dict[str, Any]
    
    parse_time_ms: int       # Performance metrics
    chunk_time_ms: int
    total_time_ms: int
```

## Best Practices

### 1. Error Handling

```python
try:
    parsed = await parser.parse(content, filename)
except ValueError as e:
    # Invalid document format
    logger.error(f"Parse error: {e}")
    raise
except MemoryError:
    # Document too large
    logger.error("Document exceeds memory limit")
    raise
```

### 2. Text Cleaning

```python
@staticmethod
def clean_text(text: str) -> str:
    # Remove control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    # Normalize line endings
    text = text.replace('\r\n', '\n')
    return text.strip()
```

### 3. Handling Large Documents

```python
# For very large documents:
if len(content) > 50 * 1024 * 1024:  # 50MB
    # Stream processing or reject
    raise ValueError("Document too large")

# For many pages:
if page_count > 1000:
    # Process in batches
    # Store intermediate results
```

### 4. Encoding Detection

```python
def _detect_encoding(self, content: bytes) -> str:
    result = chardet.detect(content)
    confidence = result.get('confidence', 0)
    
    # Require high confidence
    if confidence < 0.7:
        return 'utf-8'  # Safe default
    
    return result.get('encoding', 'utf-8')
```

## Performance Optimization

### 1. Async Processing
All parsers are async-ready:
```python
async def parse(self, content: bytes, filename: str) -> ParsedDocument:
```

### 2. Memory Management
```python
# Use context managers for documents
with fitz.open(stream=content) as doc:
    # Process pages
# Memory released automatically
```

### 3. Batch Processing
```python
async def process_batch(self, documents: List[Dict]) -> List[ProcessedDocument]:
    # Process multiple documents concurrently
    results = await asyncio.gather(*[
        self.process(doc['content'], doc['filename'], doc['id'])
        for doc in documents
    ])
    return results
```

## Testing Document Processing

```python
# tests/test_etl/test_parsers.py
import pytest
from etl.parsers import PDFParser

@pytest.mark.asyncio
async def test_pdf_parsing():
    with open("test.pdf", "rb") as f:
        content = f.read()
    
    parser = PDFParser()
    result = await parser.parse(content, "test.pdf")
    
    assert result.page_count > 0
    assert result.word_count > 0
    assert len(result.full_text) > 0
```

## Common Issues and Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| Empty text extraction | Scanned PDF | Enable OCR in PyMuPDF |
| Garbled characters | Wrong encoding | Use chardet detection |
| Missing tables | Complex layouts | Extract tables separately |
| Slow processing | Large files | Stream or batch process |
| Memory errors | Too many pages | Process pages in chunks |
