"""
Query transformation module for generating alternative search queries.
"""
import logging
from typing import List, Dict, Any

from llm.client import GeminiClient
from llm.prompts import QUERY_TRANSFORMATION_PROMPT
from utils.error_handler import handle_errors

logger = logging.getLogger(__name__)


class QueryTransformer:
    """Transforms user queries into multiple search queries."""

    def __init__(self, llm_client: GeminiClient):
        """
        Initialize the query transformer.

        Args:
            llm_client: Gemini client for generating transformations
        """
        self.llm_client = llm_client

    @handle_errors
    def transform(self, query: str, num_queries: int = 2) -> List[str]:
        """
        Transform user query into multiple search queries.

        Args:
            query: Original user query
            num_queries: Number of alternative queries to generate

        Returns:
            List of transformed queries including the original query
        """
        if not query or not query.strip():
            return [query]

        logger.info(f"Transforming query: {query}")

        try:
            prompt = QUERY_TRANSFORMATION_PROMPT.format(question=query)
            response = self.llm_client.generate(prompt, temperature=0.4)

            # Parse the response to extract queries
            queries = self._parse_transformed_queries(
                response,
                num_queries
            )

            # Always include original query
            result = [query] + queries

            logger.info(f"Generated {len(result)} queries: {result}")
            return result

        except Exception as e:
            logger.error(f"Error transforming query: {str(e)}")

            # Fallback to original query
            return [query]

    def _parse_transformed_queries(
        self,
        response: str,
        max_queries: int
    ) -> List[str]:
        """
        Parse transformed queries from LLM response.

        Args:
            response: Raw LLM response
            max_queries: Maximum number of queries to extract

        Returns:
            List of extracted queries
        """
        queries = []

        # Split by lines
        lines = response.strip().split('\n')

        for line in lines:
            line = line.strip()

            # Remove numbering/bullets
            line = line.lstrip(
                '0123456789.-*• '
            ).strip()

            if line and len(line) > 3:
                queries.append(line)

        # Limit number of alternative queries
        return queries[:max_queries]