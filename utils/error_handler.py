"""
Error handling utilities for the AI Knowledge Base Assistant.
"""
import logging
import traceback
from functools import wraps
from typing import Any, Callable

logger = logging.getLogger(__name__)

class KnowledgeBaseError(Exception):
    """Base exception for knowledge base errors."""
    pass

class DocumentIngestionError(KnowledgeBaseError):
    """Raised when document ingestion fails."""
    pass

class EmbeddingError(KnowledgeBaseError):
    """Raised when embedding generation fails."""
    pass

class VectorStoreError(KnowledgeBaseError):
    """Raised when vector store operations fail."""
    pass

class LLMError(KnowledgeBaseError):
    """Raised when LLM operations fail."""
    pass

class GuardrailError(KnowledgeBaseError):
    """Raised when guardrail checks fail."""
    pass

def handle_errors(func: Callable) -> Callable:
    """
    Decorator to handle errors gracefully and return user-friendly messages.
    
    Args:
        func: Function to decorate
        
    Returns:
        Wrapped function with error handling
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    return wrapper