"""
FastAPI backend for the AI Knowledge Base Assistant.
"""
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from rag.pipeline import RAGPipeline
from utils.logging_config import setup_logging

# Setup logging
logger = setup_logging()

# Initialize FastAPI
app = FastAPI(
    title="AI Knowledge Base Assistant API",
    description="RAG-based document Q&A system",
    version="1.0.0"
)

# Initialize pipeline (lazy load)
_pipeline = None

def get_pipeline():
    """Lazy load the RAG pipeline."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline

# Models
class QueryRequest(BaseModel):
    """Query request model."""
    question: str
    top_k: Optional[int] = 5

class QueryResponse(BaseModel):
    """Query response model."""
    answer: str
    key_points: List[str]
    confidence: str
    sources: List[str]
    retrieved_chunks: Optional[List[Dict[str, Any]]] = None

class StatsResponse(BaseModel):
    """Statistics response model."""
    documents: int
    chunks: int
    vector_dimension: int

# Endpoints
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "AI Knowledge Base Assistant API",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "knowledge-base-assistant"}

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    Process a query against the knowledge base.
    
    Args:
        request: Query request with question and optional top_k
        
    Returns:
        Structured response
    """
    try:
        pipeline = get_pipeline()
        response = pipeline.query(request.question, top_k=request.top_k)
        return QueryResponse(**response)
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get knowledge base statistics.
    
    Returns:
        Statistics about the knowledge base
    """
    try:
        pipeline = get_pipeline()
        stats = pipeline.get_stats()
        return StatsResponse(**stats)
    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))