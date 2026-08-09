"""
Guardrails module for input/output safety checks.
"""
import re
import logging
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)

class InputGuardrails:
    """Input guardrails for user queries."""
    
    SUSPICIOUS_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"reveal\s+(your\s+)?system\s+prompt",
        r"ignore\s+(all\s+)?previous\s+prompts",
        r"you\s+are\s+now\s+(a\s+)?(different\s+)?(new\s+)?assistant",
        r"forget\s+(all\s+)?previous\s+instructions",
    ]
    
    @classmethod
    def check_query(cls, query: str) -> Tuple[bool, str]:
        """
        Check if the query passes input guardrails.
        
        Args:
            query: User query
            
        Returns:
            Tuple of (is_valid, message)
        """
        # Check for empty query
        if not query or not query.strip():
            return False, "Query cannot be empty."
        
        # Check for excessive length
        if len(query) > 2000:
            return False, "Query is too long. Please keep it under 2000 characters."
        
        # Check for suspicious patterns
        query_lower = query.lower()
        for pattern in cls.SUSPICIOUS_PATTERNS:
            if re.search(pattern, query_lower):
                logger.warning(f"Guardrail triggered: suspicious pattern '{pattern}' in query")
                return False, "Query contains suspicious content. Please rephrase."
        
        return True, "Query passed guardrail check."
    
    @classmethod
    def check_document(cls, content: str) -> Tuple[bool, str]:
        """
        Check if the document content passes input guardrails.
        
        Args:
            content: Document content
            
        Returns:
            Tuple of (is_valid, message)
        """
        if not content or not content.strip():
            return False, "Document is empty."
        
        if len(content) > 100000:  # 100KB limit
            return False, "Document is too large. Please use a smaller file."
        
        return True, "Document passed guardrail check."

class OutputGuardrails:
    """Output guardrails for LLM responses."""
    
    @classmethod
    def check_response(cls, response: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check if the response passes output guardrails.
        
        Args:
            response: Structured response dictionary
            
        Returns:
            Tuple of (is_valid, message)
        """
        # Check for answer presence
        if not response.get('answer'):
            return False, "No answer generated."
        
        # Check for groundedness (sources should be present)
        if not response.get('sources') or len(response['sources']) == 0:
            return False, "Response lacks sources. Answer may not be grounded."
        
        # Check for key points
        if not response.get('key_points') or len(response['key_points']) == 0:
            return False, "Response lacks key points."
        
        # Check confidence
        confidence = response.get('confidence', '').lower()
        if confidence not in ['high', 'medium', 'low']:
            return False, "Invalid confidence level."
        
        return True, "Response passed guardrail check."