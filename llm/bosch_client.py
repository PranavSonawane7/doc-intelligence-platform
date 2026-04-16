"""
Bosch Azure OpenAI Client

Provides a unified interface to Bosch's Azure OpenAI deployment for:
- Text embeddings (text-embedding-ada-002)
- Chat completions (GPT-4)

Uses the custom Bosch endpoint with Bearer token authentication.
"""

import json
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

settings = get_settings()


@dataclass
class EmbeddingResponse:
    """Response from embedding API."""
    embeddings: List[List[float]]
    model: str
    token_usage: int


@dataclass 
class ChatResponse:
    """Response from chat API."""
    content: str
    role: str
    model: str
    token_usage: Dict[str, int]
    finish_reason: str


class BoschOpenAIClient:
    """
    Client for Bosch Azure OpenAI services.
    
    Handles:
    - Embedding generation
    - Chat completions
    - Rate limiting and retries
    - Token management
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        embedding_deployment: Optional[str] = None,
        chat_deployment: Optional[str] = None,
        api_version: Optional[str] = None,
        timeout: float = 60.0
    ):
        """
        Initialize the Bosch OpenAI client.
        
        Args:
            api_key: Azure OpenAI API key (defaults to env)
            base_url: Base URL for API (defaults to env)
            embedding_deployment: Embedding model deployment name
            chat_deployment: Chat model deployment name
            api_version: API version
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or settings.azure_openai_api_key
        self.base_url = base_url or settings.azure_openai_base_url
        self.embedding_deployment = embedding_deployment or settings.embedding_deployment_name
        self.chat_deployment = chat_deployment or settings.chat_deployment_name
        self.api_version = api_version or settings.azure_openai_api_version
        self.timeout = timeout
        
        # Build URLs
        self.embedding_url = (
            f"{self.base_url}/deployments/{self.embedding_deployment}"
            f"/embeddings?api-version={self.api_version}"
        )
        self.chat_url = (
            f"{self.base_url}/deployments/{self.chat_deployment}"
            f"/chat/completions?api-version={self.api_version}"
        )
        
        # Headers with Bearer token auth (Bosch-specific)
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def get_embeddings(
        self,
        texts: List[str],
        batch_size: int = 16
    ) -> EmbeddingResponse:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts per API call
            
        Returns:
            EmbeddingResponse with embeddings list
        """
        all_embeddings = []
        total_tokens = 0
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            # Process in batches
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                
                payload = {
                    "model": self.embedding_deployment,
                    "input": batch
                }
                
                response = await client.post(
                    self.embedding_url,
                    headers=self.headers,
                    json=payload
                )
                
                if response.status_code != 200:
                    raise OpenAIAPIError(
                        f"Embedding request failed: {response.status_code} - {response.text}"
                    )
                
                result = response.json()
                
                # Extract embeddings in correct order
                batch_embeddings = sorted(
                    result["data"],
                    key=lambda x: x["index"]
                )
                all_embeddings.extend([e["embedding"] for e in batch_embeddings])
                
                # Track token usage
                total_tokens += result.get("usage", {}).get("total_tokens", 0)
        
        return EmbeddingResponse(
            embeddings=all_embeddings,
            model=self.embedding_deployment,
            token_usage=total_tokens
        )
    
    async def get_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as list of floats
        """
        response = await self.get_embeddings([text])
        return response.embeddings[0]
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        system_prompt: Optional[str] = None
    ) -> ChatResponse:
        """
        Generate chat completion.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens in response
            system_prompt: Optional system message to prepend
            
        Returns:
            ChatResponse with generated content
        """
        # Prepare messages
        all_messages = []
        
        if system_prompt:
            all_messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        all_messages.extend(messages)
        
        payload = {
            "model": self.chat_deployment,
            "messages": all_messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                self.chat_url,
                headers=self.headers,
                json=payload
            )
            
            if response.status_code != 200:
                raise OpenAIAPIError(
                    f"Chat request failed: {response.status_code} - {response.text}"
                )
            
            result = response.json()
        
        choice = result["choices"][0]
        message = choice["message"]
        
        return ChatResponse(
            content=message["content"],
            role=message["role"],
            model=result["model"],
            token_usage=result.get("usage", {}),
            finish_reason=choice.get("finish_reason", "")
        )
    
    async def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        system_prompt: Optional[str] = None
    ):
        """
        Generate streaming chat completion.
        
        Yields content chunks as they arrive.
        """
        all_messages = []
        
        if system_prompt:
            all_messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        all_messages.extend(messages)
        
        payload = {
            "model": self.chat_deployment,
            "messages": all_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True
        }
        
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                self.chat_url,
                headers=self.headers,
                json=payload
            ) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                yield content
                        except json.JSONDecodeError:
                            continue
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Check API connectivity and configuration.
        
        Returns:
            Health status dict
        """
        status = {
            "embedding_configured": bool(self.embedding_deployment),
            "chat_configured": bool(self.chat_deployment),
            "api_key_set": bool(self.api_key),
            "embedding_healthy": False,
            "chat_healthy": False
        }
        
        # Test embedding endpoint
        try:
            await self.get_embedding("test")
            status["embedding_healthy"] = True
        except Exception as e:
            status["embedding_error"] = str(e)
        
        # Test chat endpoint
        try:
            await self.chat([{"role": "user", "content": "hi"}], max_tokens=5)
            status["chat_healthy"] = True
        except Exception as e:
            status["chat_error"] = str(e)
        
        return status


class OpenAIAPIError(Exception):
    """Custom exception for OpenAI API errors."""
    pass
