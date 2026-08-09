"""
Embedding generation module.
"""
import os
import logging
from typing import List, Optional

import google.generativeai as genai

from utils.error_handler import EmbeddingError, handle_errors

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Handles embedding generation for text chunks."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the embedding generator.
        
        Args:
            api_key: Gemini API key (defaults to env variable)
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        genai.configure(api_key=self.api_key)
        self.model_name = os.getenv("EMBEDDING_MODEL", "text-embedding-004")
        logger.info(f"Initialized EmbeddingGenerator with model: {self.model_name}")
    
    @handle_errors
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        try:
            logger.info(f"Generating embeddings for {len(texts)} texts")
            result = genai.embed_content(
                model=self.model_name,
                content=texts,
                task_type="retrieval_document"
            )
            
            embeddings = result['embedding']
            logger.info(f"Generated {len(embeddings)} embeddings")
            return embeddings
            
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {str(e)}")
    
    @handle_errors
    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate an embedding for a query.
        
        Args:
            query: Query string
            
        Returns:
            Query embedding vector
        """
        try:
            logger.info("Generating query embedding")
            result = genai.embed_content(
                model=self.model_name,
                content=query,
                task_type="retrieval_query"
            )
            
            embedding = result['embedding']
            logger.info("Query embedding generated successfully")
            return embedding
            
        except Exception as e:
            raise EmbeddingError(f"Failed to generate query embedding: {str(e)}")