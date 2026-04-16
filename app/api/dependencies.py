"""
API Dependencies

Provides dependency injection for:
- Database sessions
- Authentication (future)
- Common utilities
"""

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession

from app.services.database import async_session_maker


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Dependency that provides a database session.
    Automatically handles session lifecycle (commit/rollback/close).
    """
    async with async_session_maker() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
