"""
Helper utilities for the AI Knowledge Base Assistant.
"""
import hashlib
from typing import List, Dict, Any

def generate_chunk_id(text: str, source: str, index: int) -> str:
    """
    Generate a unique ID for a text chunk.
    
    Args:
        text: Chunk text
        source: Source filename
        index: Chunk index
        
    Returns:
        Unique chunk ID
    """
    content = f"{source}_{index}_{text[:100]}"
    return hashlib.md5(content.encode()).hexdigest()[:12]

def format_sources(sources: List[Dict[str, Any]]) -> List[str]:
    """
    Format source information for display.
    
    Args:
        sources: List of source dictionaries
        
    Returns:
        Formatted source strings
    """
    formatted = []
    for source in sources:
        if 'page' in source:
            formatted.append(f"{source['source']} (page {source['page']})")
        else:
            formatted.append(source['source'])
    return formatted

def truncate_text(text: str, max_length: int = 500) -> str:
    """
    Truncate text to a maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."