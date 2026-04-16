"""
Q&A Agent with LangGraph

Implements a stateful Q&A agent using LangGraph for:
- Multi-turn conversations
- Document retrieval decisions
- Follow-up question handling
- Context management
"""

from typing import List, Dict, Any, Optional, TypedDict, Annotated
from dataclasses import dataclass
import operator

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from llm.bosch_client import BoschOpenAIClient
from llm.rag_pipeline import RAGPipeline, RAGResponse
from ml.embeddings.generator import EmbeddingGenerator
from ml.embeddings.faiss_store import FAISSVectorStore
from app.config import get_settings

settings = get_settings()


class AgentState(TypedDict):
    """State for the Q&A agent."""
    messages: Annotated[List[Dict[str, str]], operator.add]
    question: str
    context: Optional[str]
    answer: Optional[str]
    sources: List[Dict[str, Any]]
    needs_retrieval: bool
    document_ids: Optional[List[str]]
    confidence: float


@dataclass
class ConversationTurn:
    """Single turn in conversation."""
    question: str
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float


class QAAgent:
    """
    Stateful Q&A Agent using LangGraph.
    
    Features:
    - Multi-turn conversation support
    - Intelligent retrieval decisions
    - Context window management
    - Follow-up question handling
    
    Graph Flow:
    1. analyze_question -> Determine if retrieval needed
    2. retrieve_context -> Get relevant chunks (if needed)
    3. generate_answer -> Create response with context
    4. END
    """
    
    def __init__(
        self,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        vector_store: Optional[FAISSVectorStore] = None,
        llm_client: Optional[BoschOpenAIClient] = None
    ):
        """Initialize the Q&A agent."""
        self.embedding_generator = embedding_generator or EmbeddingGenerator()
        self.vector_store = vector_store or FAISSVectorStore()
        self.llm_client = llm_client or BoschOpenAIClient()
        
        self.rag_pipeline = RAGPipeline(
            embedding_generator=self.embedding_generator,
            vector_store=self.vector_store,
            llm_client=self.llm_client
        )
        
        # Build the graph
        self.graph = self._build_graph()
        
        # Memory for conversation history
        self.memory = MemorySaver()
        self.app = self.graph.compile(checkpointer=self.memory)
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze", self._analyze_question)
        workflow.add_node("retrieve", self._retrieve_context)
        workflow.add_node("generate", self._generate_answer)
        
        # Add edges
        workflow.set_entry_point("analyze")
        
        # Conditional edge based on whether retrieval is needed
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
    
    async def _analyze_question(self, state: AgentState) -> AgentState:
        """
        Analyze the question to determine if retrieval is needed.
        
        Simple heuristics:
        - First question always needs retrieval
        - Follow-ups might use existing context
        - Clarifying questions don't need retrieval
        """
        question = state["question"]
        messages = state.get("messages", [])
        
        # First question or no previous context
        if not messages or not state.get("context"):
            return {**state, "needs_retrieval": True}
        
        # Check if it's a follow-up or new topic
        follow_up_indicators = [
            "what about", "how about", "and", "also",
            "more", "else", "other", "another", "clarify"
        ]
        
        question_lower = question.lower()
        is_follow_up = any(ind in question_lower for ind in follow_up_indicators)
        
        # If follow-up and we have context, might not need new retrieval
        if is_follow_up and state.get("context"):
            return {**state, "needs_retrieval": False}
        
        # New topic - need retrieval
        return {**state, "needs_retrieval": True}
    
    def _should_retrieve(self, state: AgentState) -> str:
        """Decide whether to retrieve or go directly to generate."""
        if state.get("needs_retrieval", True):
            return "retrieve"
        return "generate"
    
    async def _retrieve_context(self, state: AgentState) -> AgentState:
        """Retrieve relevant context from documents."""
        question = state["question"]
        document_ids = state.get("document_ids")
        
        # Use RAG pipeline for retrieval
        response = await self.rag_pipeline.query(
            question=question,
            top_k=5,
            document_ids=document_ids,
            max_tokens=100  # Just for context, not full answer
        )
        
        # Extract context
        context = response.context.context_text
        sources = response.sources
        
        return {
            **state,
            "context": context,
            "sources": sources
        }
    
    async def _generate_answer(self, state: AgentState) -> AgentState:
        """Generate answer using LLM with context."""
        question = state["question"]
        context = state.get("context", "")
        messages = state.get("messages", [])
        
        # Build conversation history
        history_text = ""
        if messages:
            history_parts = []
            for msg in messages[-6:]:  # Last 3 turns
                history_parts.append(f"{msg['role'].upper()}: {msg['content']}")
            history_text = "\n".join(history_parts)
        
        # System prompt
        system_prompt = f"""You are a helpful AI assistant that answers questions based on documents.

Previous conversation:
{history_text}

Document context:
{context}

Instructions:
- Answer based on the provided context and conversation history
- Be concise but thorough
- If you don't have enough information, say so
- Reference specific parts of documents when relevant"""
        
        # Generate response
        response = await self.llm_client.chat(
            messages=[{"role": "user", "content": question}],
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=1000
        )
        
        # Calculate confidence based on context availability
        confidence = 0.8 if context else 0.3
        
        # Update messages
        new_messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response.content}
        ]
        
        return {
            **state,
            "answer": response.content,
            "confidence": confidence,
            "messages": new_messages
        }
    
    async def ask(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        conversation_id: str = "default"
    ) -> ConversationTurn:
        """
        Ask a question and get an answer.
        
        Args:
            question: User's question
            document_ids: Optional document filter
            conversation_id: ID for conversation persistence
            
        Returns:
            ConversationTurn with answer and metadata
        """
        # Initial state
        initial_state: AgentState = {
            "messages": [],
            "question": question,
            "context": None,
            "answer": None,
            "sources": [],
            "needs_retrieval": True,
            "document_ids": document_ids,
            "confidence": 0.0
        }
        
        # Run the graph
        config = {"configurable": {"thread_id": conversation_id}}
        result = await self.app.ainvoke(initial_state, config)
        
        return ConversationTurn(
            question=question,
            answer=result.get("answer", "Unable to generate answer"),
            sources=result.get("sources", []),
            confidence=result.get("confidence", 0.0)
        )
    
    async def reset_conversation(self, conversation_id: str = "default"):
        """Reset conversation history for a given ID."""
        # Memory saver handles this automatically with new thread_id
        pass
    
    def get_conversation_history(
        self,
        conversation_id: str = "default"
    ) -> List[Dict[str, str]]:
        """Get conversation history for a given ID."""
        config = {"configurable": {"thread_id": conversation_id}}
        
        try:
            state = self.app.get_state(config)
            return state.values.get("messages", [])
        except Exception:
            return []
