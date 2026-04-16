"""
Application Configuration
Loads environment variables and provides settings across the application.
"""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Application
    app_name: str = "Document Intelligence Platform"
    app_version: str = "1.0.0"
    debug: bool = False
    secret_key: str = "change-me-in-production"
    
    # Bosch Azure OpenAI
    azure_openai_api_key: str = ""
    embedding_deployment_name: str = "text-embedding-ada-002"
    chat_deployment_name: str = "gpt-4"
    azure_openai_api_version: str = "2024-02-15-preview"
    azure_openai_base_url: str = "https://aoai-farm.bosch-temp.com/api/openai"
    
    # Database
    database_url: str = "postgresql+asyncpg://docai_user:docai_password@localhost:5432/docai_db"
    database_url_sync: str = "postgresql://docai_user:docai_password@localhost:5432/docai_db"
    
    # Redis
    redis_url: str = "redis://localhost:6379/0"
    
    # AWS S3
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_s3_bucket: str = "doc-intelligence-bucket"
    aws_region: str = "eu-central-1"
    use_s3: bool = False
    
    # Storage Paths
    local_storage_path: str = "./storage/documents"
    faiss_index_path: str = "./storage/faiss_index"
    model_storage_path: str = "./storage/models"
    
    @property
    def embedding_url(self) -> str:
        """Full URL for embedding API."""
        return f"{self.azure_openai_base_url}/deployments/{self.embedding_deployment_name}/embeddings?api-version={self.azure_openai_api_version}"
    
    @property
    def chat_url(self) -> str:
        """Full URL for chat API."""
        return f"{self.azure_openai_base_url}/deployments/{self.chat_deployment_name}/chat/completions?api-version={self.azure_openai_api_version}"
    
    @property
    def openai_headers(self) -> dict:
        """Headers for OpenAI API requests."""
        return {
            "Authorization": f"Bearer {self.azure_openai_api_key}",
            "Content-Type": "application/json"
        }
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
