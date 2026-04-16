# RAG Pipeline & LangGraph - Deep Dive

## What is RAG?

**Retrieval-Augmented Generation (RAG)** combines:
1. **Retrieval**: Find relevant documents/chunks
2. **Augmentation**: Add context to prompt
3. **Generation**: LLM generates answer with context

```
User Question → Embed → Search → Retrieve Chunks → Build Context → LLM → Answer
```

## Why RAG?

1. **Up-to-date knowledge** - Use your own documents
2. **Source citations** - Know where answers come from
3. **Reduces hallucination** - Grounded in real content
4. **Domain-specific** - Works with your data

## RAG Pipeline Implementation

### The RAG Flow (`llm/rag_pipeline.py`)

```python
class RAGPipeline:
    async def query(self, question: str, top_k: int = 5) -> RAGResponse:
        # Step 1: Embed the question
        query_embedding = await self._embed_query(question)
        
        # Step 2: Retrieve relevant chunks
        context = await self._retrieve_context(query_embedding, top_k)
        
        # Step 3: Generate answer
        answer = await self._generate_answer(question, context)
        
        # Step 4: Return with sources
        return RAGResponse(answer=answer, sources=context.chunks)
```

### Step 1: Query Embedding

```python
async def _embed_query(self, question: str) -> np.ndarray:
    # Same embedding model as documents
    result = await self.embedding_generator.generate_embedding(question)
    return result.embedding
```

**Why same model?** Vectors must be in same space for similarity comparison.

### Step 2: Retrieval

```python
async def _retrieve_context(
    self,
    query_embedding: np.ndarray,
    top_k: int
) -> RAGContext:
    # Search FAISS for similar chunks
    chunks = self.vector_store.search(
        query_embedding=query_embedding,
        top_k=top_k
    )
    
    # Build context text
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[Document: {chunk.document_id}, Chunk {i+1}]\n{chunk.content}"
        )
    
    return RAGContext(
        chunks=chunks,
        context_text="\n\n---\n\n".join(context_parts)
    )
```

### Step 3: Generation

```python
SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided document context.

Instructions:
- Answer ONLY based on the provided context
- If the context doesn't contain relevant information, say so
- Cite specific parts of the documents when relevant

Context from documents:
{context}
"""

async def _generate_answer(
    self,
    question: str,
    context: RAGContext
) -> str:
    system_prompt = self.SYSTEM_PROMPT.format(context=context.context_text)
    
    response = await self.llm_client.chat(
        messages=[{"role": "user", "content": question}],
        system_prompt=system_prompt,
        temperature=0.3  # Lower for factual answers
    )
    
    return response.content
```

## LangGraph Q&A Agent

### What is LangGraph?

LangGraph is a library for building stateful, multi-step AI agents. It's better than basic chains because:

1. **State management** - Track conversation context
2. **Conditional logic** - Different paths based on input
3. **Loops** - Can retry or iterate
4. **Memory** - Remember previous interactions

### Agent Architecture (`llm/agents/qa_agent.py`)

```
                    ┌─────────────┐
                    │   START     │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │   ANALYZE   │  Determine if retrieval needed
                    └──────┬──────┘
                           │
              ┌────────────┴────────────┐
              │                         │
       needs_retrieval?           no_retrieval
              │                         │
       ┌──────▼──────┐                 │
       │  RETRIEVE   │                 │
       └──────┬──────┘                 │
              │                         │
              └────────────┬────────────┘
                           │
                    ┌──────▼──────┐
                    │  GENERATE   │  Create answer
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │    END      │
                    └─────────────┘
```

### State Definition

```python
from typing import TypedDict, Annotated
import operator

class AgentState(TypedDict):
    messages: Annotated[List[Dict], operator.add]  # Chat history
    question: str                                   # Current question
    context: Optional[str]                          # Retrieved context
    answer: Optional[str]                           # Generated answer
    sources: List[Dict]                             # Source citations
    needs_retrieval: bool                           # Retrieval decision
    document_ids: Optional[List[str]]               # Document filter
    confidence: float                               # Answer confidence
```

### Building the Graph

```python
from langgraph.graph import StateGraph, END

def _build_graph(self) -> StateGraph:
    workflow = StateGraph(AgentState)
    
    # Add nodes (processing steps)
    workflow.add_node("analyze", self._analyze_question)
    workflow.add_node("retrieve", self._retrieve_context)
    workflow.add_node("generate", self._generate_answer)
    
    # Add edges (flow)
    workflow.set_entry_point("analyze")
    
    # Conditional edge based on analysis
    workflow.add_conditional_edges(
        "analyze",
        self._should_retrieve,
        {
            "retrieve": "retrieve",
            "generate": "generate"
        }
    )
    
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    
    return workflow
```

### Analyze Node

```python
async def _analyze_question(self, state: AgentState) -> AgentState:
    """Determine if retrieval is needed."""
    question = state["question"]
    messages = state.get("messages", [])
    
    # First question always needs retrieval
    if not messages:
        return {**state, "needs_retrieval": True}
    
    # Check for follow-up indicators
    follow_up_indicators = ["what about", "how about", "also", "more"]
    is_follow_up = any(ind in question.lower() for ind in follow_up_indicators)
    
    # Follow-ups might use existing context
    if is_follow_up and state.get("context"):
        return {**state, "needs_retrieval": False}
    
    return {**state, "needs_retrieval": True}
```

### Conditional Routing

```python
def _should_retrieve(self, state: AgentState) -> str:
    """Route based on retrieval decision."""
    if state.get("needs_retrieval", True):
        return "retrieve"
    return "generate"
```

### Memory with Checkpointing

```python
from langgraph.checkpoint.memory import MemorySaver

# Create memory for conversation persistence
self.memory = MemorySaver()
self.app = self.graph.compile(checkpointer=self.memory)

# Each conversation has a thread_id
config = {"configurable": {"thread_id": conversation_id}}
result = await self.app.ainvoke(initial_state, config)
```

## Document Summarization

### Summarizer (`llm/summarizer.py`)

```python
class SummaryLength(Enum):
    SHORT = "short"      # ~50 words
    MEDIUM = "medium"    # ~150 words
    DETAILED = "detailed"  # ~300 words

async def summarize(self, text: str, length: SummaryLength) -> Summary:
    prompt = PROMPTS[length].format(text=text)
    
    response = await self.llm_client.chat(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    
    return Summary(
        text=response.content,
        key_points=await self._extract_key_points(text)
    )
```

### Handling Long Documents

```python
def _prepare_long_document(self, text: str, max_chars: int = 15000) -> str:
    """Take beginning, middle, and end portions."""
    if len(text) <= max_chars:
        return text
    
    chunk_size = max_chars // 3
    
    beginning = text[:chunk_size]
    middle_start = len(text) // 2 - chunk_size // 2
    middle = text[middle_start:middle_start + chunk_size]
    end = text[-chunk_size:]
    
    return f"{beginning}\n\n[...]\n\n{middle}\n\n[...]\n\n{end}"
```

### Hierarchical Summarization

For very long documents:
```python
async def summarize_chunks(self, chunks: List[str]) -> Summary:
    # Step 1: Summarize each chunk
    chunk_summaries = []
    for chunk in chunks:
        mini_summary = await self.summarize(chunk, SummaryLength.SHORT)
        chunk_summaries.append(mini_summary.text)
    
    # Step 2: Combine and summarize again
    combined = "\n\n".join(chunk_summaries)
    return await self.summarize(combined, SummaryLength.MEDIUM)
```

## Streaming Responses

For better UX, stream responses as they generate:

```python
async def query_stream(self, question: str):
    """Stream RAG response."""
    # Get context first (non-streaming)
    context = await self._retrieve_context(...)
    
    # Stream the answer
    async for chunk in self.llm_client.chat_stream(
        messages=[{"role": "user", "content": question}],
        system_prompt=system_prompt
    ):
        yield chunk  # Yield each token as it arrives
```

## Prompt Engineering Tips

### 1. Clear Instructions

```python
SYSTEM_PROMPT = """You are a helpful assistant.

CRITICAL RULES:
1. ONLY use information from the provided context
2. If information is not in context, say "I don't have that information"
3. Always cite sources like [Doc: xyz, Chunk 1]
4. Be concise but complete

Context:
{context}
"""
```

### 2. Few-Shot Examples

```python
SYSTEM_PROMPT = """...

Example:
Question: What is the revenue for Q3?
Context: [Doc: report.pdf] Q3 revenue was $5.2M, up 15% from Q2.
Answer: According to the quarterly report, Q3 revenue was $5.2M, representing a 15% increase from Q2. [Source: report.pdf]

Now answer the user's question.
"""
```

### 3. Output Format

```python
SYSTEM_PROMPT = """...

Format your response as:
**Answer**: [Your answer here]
**Confidence**: [High/Medium/Low]
**Sources**: [List relevant document sections]
"""
```

## Debugging RAG

### 1. Check Retrieval Quality

```python
# Log retrieved chunks
for chunk in context.chunks:
    print(f"Score: {chunk.score:.3f}")
    print(f"Content: {chunk.content[:200]}...")
    print("---")
```

### 2. Inspect Context

```python
# Print full context sent to LLM
print(f"Context length: {len(context.context_text)} chars")
print(context.context_text)
```

### 3. Test Embedding Similarity

```python
# Verify question-chunk similarity
from scipy.spatial.distance import cosine

q_embed = await generator.generate_embedding(question)
c_embed = await generator.generate_embedding(chunk.content)

similarity = 1 - cosine(q_embed, c_embed)
print(f"Similarity: {similarity:.3f}")
```

## Performance Optimization

### 1. Caching

```python
# Cache embeddings
@lru_cache(maxsize=1000)
def get_embedding_cached(text_hash):
    return generate_embedding(text)
```

### 2. Batch Processing

```python
# Batch multiple questions
questions = ["Q1?", "Q2?", "Q3?"]
embeddings = await generator.generate_embeddings(questions)
results = vector_store.search_batch(embeddings, top_k=5)
```

### 3. Limit Context Size

```python
# Don't exceed token limits
MAX_CONTEXT_TOKENS = 3000

while count_tokens(context) > MAX_CONTEXT_TOKENS:
    context.chunks = context.chunks[:-1]  # Remove lowest score
```
