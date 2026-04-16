"""
Storage Service

Provides unified interface for file storage:
- Local filesystem storage (development)
- AWS S3 storage (production)
"""

import os
from pathlib import Path
from typing import Optional
import hashlib

import boto3
from botocore.exceptions import ClientError

from app.config import get_settings

settings = get_settings()


class StorageService:
    """
    Unified storage service supporting both local and S3 storage.
    Automatically chooses based on configuration.
    """
    
    def __init__(self):
        self.use_s3 = settings.use_s3
        
        if self.use_s3:
            self.s3_client = boto3.client(
                's3',
                aws_access_key_id=settings.aws_access_key_id,
                aws_secret_access_key=settings.aws_secret_access_key,
                region_name=settings.aws_region
            )
            self.bucket = settings.aws_s3_bucket
        else:
            self.local_path = Path(settings.local_storage_path)
            self.local_path.mkdir(parents=True, exist_ok=True)
    
    async def save_file(
        self,
        content: bytes,
        filename: str,
        doc_id: str
    ) -> str:
        """
        Save a file to storage.
        
        Args:
            content: File content as bytes
            filename: Original filename
            doc_id: Document ID for organizing storage
            
        Returns:
            Storage path/key for the file
        """
        # Generate storage path
        file_ext = os.path.splitext(filename)[1]
        storage_key = f"documents/{doc_id}/{doc_id}{file_ext}"
        
        if self.use_s3:
            return await self._save_to_s3(content, storage_key)
        else:
            return await self._save_to_local(content, storage_key)
    
    async def _save_to_s3(self, content: bytes, key: str) -> str:
        """Save file to S3."""
        try:
            self.s3_client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=content
            )
            return f"s3://{self.bucket}/{key}"
        except ClientError as e:
            raise StorageError(f"Failed to upload to S3: {e}")
    
    async def _save_to_local(self, content: bytes, key: str) -> str:
        """Save file to local filesystem."""
        file_path = self.local_path / key
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'wb') as f:
            f.write(content)
        
        return str(file_path)
    
    async def get_file(self, storage_path: str) -> bytes:
        """
        Retrieve a file from storage.
        
        Args:
            storage_path: Path returned from save_file
            
        Returns:
            File content as bytes
        """
        if storage_path.startswith("s3://"):
            return await self._get_from_s3(storage_path)
        else:
            return await self._get_from_local(storage_path)
    
    async def _get_from_s3(self, path: str) -> bytes:
        """Get file from S3."""
        # Parse s3://bucket/key format
        path = path.replace("s3://", "")
        bucket, key = path.split("/", 1)
        
        try:
            response = self.s3_client.get_object(Bucket=bucket, Key=key)
            return response['Body'].read()
        except ClientError as e:
            raise StorageError(f"Failed to download from S3: {e}")
    
    async def _get_from_local(self, path: str) -> bytes:
        """Get file from local filesystem."""
        try:
            with open(path, 'rb') as f:
                return f.read()
        except FileNotFoundError:
            raise StorageError(f"File not found: {path}")
    
    async def delete_file(self, storage_path: str) -> bool:
        """
        Delete a file from storage.
        
        Args:
            storage_path: Path returned from save_file
            
        Returns:
            True if deleted successfully
        """
        if storage_path.startswith("s3://"):
            return await self._delete_from_s3(storage_path)
        else:
            return await self._delete_from_local(storage_path)
    
    async def _delete_from_s3(self, path: str) -> bool:
        """Delete file from S3."""
        path = path.replace("s3://", "")
        bucket, key = path.split("/", 1)
        
        try:
            self.s3_client.delete_object(Bucket=bucket, Key=key)
            return True
        except ClientError:
            return False
    
    async def _delete_from_local(self, path: str) -> bool:
        """Delete file from local filesystem."""
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return False
    
    async def file_exists(self, storage_path: str) -> bool:
        """Check if a file exists in storage."""
        if storage_path.startswith("s3://"):
            path = storage_path.replace("s3://", "")
            bucket, key = path.split("/", 1)
            try:
                self.s3_client.head_object(Bucket=bucket, Key=key)
                return True
            except ClientError:
                return False
        else:
            return os.path.exists(storage_path)
    
    @staticmethod
    def compute_hash(content: bytes) -> str:
        """Compute SHA-256 hash of content."""
        return hashlib.sha256(content).hexdigest()


class StorageError(Exception):
    """Custom exception for storage operations."""
    pass
