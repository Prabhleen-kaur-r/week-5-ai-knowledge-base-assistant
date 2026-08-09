"""
Structured output module for LLM responses.
"""
import json
import logging
import re
from typing import Dict, Any, List, Optional

from pydantic import BaseModel, Field, validator

logger = logging.getLogger(__name__)


class ResearchAnswer(BaseModel):
    """Structured answer model."""

    answer: str = Field(
        ...,
        description="The main answer to the question"
    )

    key_points: List[str] = Field(
        ...,
        description="Key takeaways from the answer"
    )

    confidence: str = Field(
        ...,
        description="Confidence level: high, medium, or low"
    )

    sources: List[str] = Field(
        ...,
        description="Source filenames used"
    )

    @validator("confidence")
    def validate_confidence(cls, v):
        """Validate confidence value."""

        if v.lower() not in ["high", "medium", "low"]:
            raise ValueError(
                "confidence must be high, medium, or low"
            )

        return v.lower()

    class Config:
        json_schema_extra = {
            "example": {
                "answer": (
                    "The company offers 20 days of annual leave "
                    "for full-time employees."
                ),
                "key_points": [
                    "20 days annual leave",
                    "Full-time employees only",
                    "Must be approved by manager"
                ],
                "confidence": "high",
                "sources": [
                    "company_policy.pdf"
                ]
            }
        }


# ============================================================
# REVISED: Enhanced parsing with multiple strategies
# ============================================================
def parse_structured_response(
    response_text: str
) -> Dict[str, Any]:
    """
    Parse structured response from LLM.

    Handles:
    - Pure JSON responses
    - JSON inside Markdown code fences
    - JSON surrounded by explanatory text
    - Minor formatting variations
    - Plain-text fallback responses

    Args:
        response_text: Raw response text from LLM.

    Returns:
        Parsed structured response dictionary.
    """

    if not response_text:
        logger.warning("Empty LLM response")
        return _create_fallback_response(
            "Empty response from language model"
        )

    try:
        text = response_text.strip()

        # Try multiple parsing strategies
        strategies = [
            _parse_pure_json,
            _parse_markdown_json,
            _parse_extracted_json,
            _parse_key_value,
            _parse_fallback
        ]

        for strategy in strategies:
            try:
                result = strategy(text)
                if result and _validate_response(result):
                    logger.info(f"Successfully parsed using {strategy.__name__}")
                    # Ensure the response is a dict with proper fields
                    return result
            except Exception as e:
                logger.debug(f"Strategy {strategy.__name__} failed: {str(e)}")
                continue

        # If all strategies fail, use the text as the answer
        logger.warning("All parsing strategies failed, using fallback")
        return _create_text_fallback_response(text)

    except Exception as e:
        logger.error(
            f"Error parsing structured response: {str(e)}"
        )
        return _create_fallback_response(
            f"Error: {str(e)}"
        )


def _parse_pure_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse as pure JSON."""
    try:
        data = json.loads(text)
        # Try to validate with Pydantic
        answer = ResearchAnswer(**data)
        return answer.dict()
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _parse_markdown_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON from markdown code blocks."""
    # Remove markdown code fences
    text = re.sub(r'```json\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'```JSON\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()
    
    # Try to parse as JSON
    return _parse_pure_json(text)


def _parse_extracted_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON from surrounding text."""
    # Try to find JSON between curly braces
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if json_match:
        json_str = json_match.group()
        try:
            data = json.loads(json_str)
            answer = ResearchAnswer(**data)
            return answer.dict()
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    
    # Try greedy JSON extraction
    json_match = re.search(r'\{.*\}', text, re.DOTALL)
    if json_match:
        json_str = json_match.group()
        try:
            data = json.loads(json_str)
            answer = ResearchAnswer(**data)
            return answer.dict()
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    
    return None


def _parse_key_value(text: str) -> Optional[Dict[str, Any]]:
    """Parse as key-value pairs from JSON-like text."""
    result = {}
    
    # Extract answer
    answer_match = re.search(r'"answer"\s*:\s*"([^"]*)"', text, re.DOTALL)
    if answer_match:
        result['answer'] = answer_match.group(1)
    
    # Extract key_points
    points_match = re.search(r'"key_points"\s*:\s*\[([^\]]*)\]', text, re.DOTALL)
    if points_match:
        points_str = points_match.group(1)
        points = re.findall(r'"([^"]*)"', points_str)
        result['key_points'] = points if points else []
    
    # Extract confidence
    confidence_match = re.search(r'"confidence"\s*:\s*"([^"]*)"', text, re.DOTALL)
    if confidence_match:
        result['confidence'] = confidence_match.group(1)
    
    # Extract sources
    sources_match = re.search(r'"sources"\s*:\s*\[([^\]]*)\]', text, re.DOTALL)
    if sources_match:
        sources_str = sources_match.group(1)
        sources = re.findall(r'"([^"]*)"', sources_str)
        result['sources'] = sources if sources else []
    
    # Validate we have the minimum required fields
    if 'answer' in result and result['answer']:
        result.setdefault('key_points', ['Response from retrieved documents'])
        result.setdefault('confidence', 'medium')
        result.setdefault('sources', [])
        return result
    
    return None


def _parse_fallback(text: str) -> Optional[Dict[str, Any]]:
    """Ultimate fallback - extract any meaningful text."""
    # Clean the text
    text = text.strip()
    
    # Remove any JSON artifacts
    if text.startswith('{') or text.startswith('"'):
        text = text.strip('{}"\'')
    
    # If there's meaningful text, use it
    if len(text) > 10:
        return {
            'answer': text,
            'key_points': ['Response generated from retrieved context'],
            'confidence': 'medium',
            'sources': []
        }
    
    return None


def _validate_response(data: Dict[str, Any]) -> bool:
    """Validate that the response has required fields."""
    if not data:
        return False
    
    # Check required fields
    if 'answer' not in data or not data['answer']:
        return False
    
    # Ensure key_points is a list
    if 'key_points' not in data:
        data['key_points'] = []
    elif not isinstance(data['key_points'], list):
        data['key_points'] = [str(data['key_points'])]
    
    # Ensure confidence is valid
    if 'confidence' not in data:
        data['confidence'] = 'medium'
    else:
        confidence = data['confidence'].lower()
        if confidence not in ['high', 'medium', 'low']:
            data['confidence'] = 'medium'
    
    # Ensure sources is a list
    if 'sources' not in data:
        data['sources'] = []
    elif not isinstance(data['sources'], list):
        data['sources'] = []
    
    return True


def _create_text_fallback_response(
    response_text: str
) -> Dict[str, Any]:
    """
    Create a structured response from a plain-text LLM answer.

    This prevents the UI from showing a generic parsing error
    when the LLM provides a useful natural-language answer.
    """
    # Clean the text
    text = response_text.strip()
    
    # Remove any JSON artifacts
    if text.startswith('{') or text.startswith('"'):
        text = text.strip('{}"\'')
    
    return {
        "answer": text,
        "key_points": [
            "Response generated from retrieved document context"
        ],
        "confidence": "medium",
        "sources": []
    }


def _create_fallback_response(
    error_message: str
) -> Dict[str, Any]:
    """
    Create a fallback response when parsing fails completely.

    Args:
        error_message: Error message to include.

    Returns:
        Structured response dictionary.
    """

    return {
        "answer": (
            "I encountered an error while processing "
            f"the response: {error_message}"
        ),
        "key_points": [
            "Response processing error"
        ],
        "confidence": "low",
        "sources": []
    }