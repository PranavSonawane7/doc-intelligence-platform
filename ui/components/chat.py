"""
Chat Component

Reusable chat interface component for Q&A.
"""

import streamlit as st
from typing import List, Dict, Callable, Optional


class ChatInterface:
    """
    Reusable chat interface component.
    
    Features:
    - Message history
    - Streaming support
    - Source citations
    - Customizable styling
    """
    
    def __init__(
        self,
        key: str = "chat",
        avatar_user: str = "👤",
        avatar_assistant: str = "🤖"
    ):
        """
        Initialize chat interface.
        
        Args:
            key: Unique key for session state
            avatar_user: Avatar for user messages
            avatar_assistant: Avatar for assistant messages
        """
        self.key = key
        self.avatar_user = avatar_user
        self.avatar_assistant = avatar_assistant
        
        # Initialize session state
        if f"{key}_messages" not in st.session_state:
            st.session_state[f"{key}_messages"] = []
    
    @property
    def messages(self) -> List[Dict]:
        """Get message history."""
        return st.session_state[f"{self.key}_messages"]
    
    def add_message(
        self,
        role: str,
        content: str,
        sources: Optional[List[Dict]] = None
    ):
        """Add a message to history."""
        message = {
            "role": role,
            "content": content
        }
        if sources:
            message["sources"] = sources
        
        st.session_state[f"{self.key}_messages"].append(message)
    
    def clear_history(self):
        """Clear message history."""
        st.session_state[f"{self.key}_messages"] = []
    
    def render_messages(self):
        """Render all messages."""
        for message in self.messages:
            avatar = self.avatar_user if message["role"] == "user" else self.avatar_assistant
            
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])
                
                # Render sources if present
                if "sources" in message and message["sources"]:
                    self._render_sources(message["sources"])
    
    def _render_sources(self, sources: List[Dict]):
        """Render source citations."""
        with st.expander(f"📚 {len(sources)} Source(s)"):
            for i, source in enumerate(sources):
                st.markdown(f"**Source {i+1}**")
                
                if "document_id" in source:
                    st.caption(f"Document: {source['document_id']}")
                
                if "content_preview" in source:
                    st.text(source["content_preview"][:300] + "...")
                
                if "relevance_score" in source:
                    st.progress(source["relevance_score"], text=f"Relevance: {source['relevance_score']:.1%}")
                
                st.markdown("---")
    
    def render_input(
        self,
        placeholder: str = "Type your message...",
        on_submit: Optional[Callable] = None
    ) -> Optional[str]:
        """
        Render chat input.
        
        Args:
            placeholder: Input placeholder text
            on_submit: Callback function when message submitted
            
        Returns:
            User input if submitted, None otherwise
        """
        if prompt := st.chat_input(placeholder):
            # Add user message
            self.add_message("user", prompt)
            
            # Call callback if provided
            if on_submit:
                on_submit(prompt)
            
            return prompt
        
        return None
    
    def render_thinking(self):
        """Render thinking indicator."""
        return st.spinner("Thinking...")
    
    def render_streaming(self, stream_generator):
        """
        Render streaming response.
        
        Args:
            stream_generator: Generator yielding response chunks
            
        Returns:
            Complete response text
        """
        with st.chat_message("assistant", avatar=self.avatar_assistant):
            placeholder = st.empty()
            full_response = ""
            
            for chunk in stream_generator:
                full_response += chunk
                placeholder.markdown(full_response + "▌")
            
            placeholder.markdown(full_response)
        
        return full_response
