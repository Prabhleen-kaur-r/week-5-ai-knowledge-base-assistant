"""
Reranking module for improving retrieval results.
"""

import logging
import re
from typing import List, Dict, Any

from llm.client import GeminiClient
from utils.error_handler import handle_errors


logger = logging.getLogger(__name__)


class Reranker:
    """Reranks retrieval results using LLM."""

    def __init__(self, llm_client: GeminiClient):
        """
        Initialize the reranker.

        Args:
            llm_client: Gemini client for relevance scoring
        """
        self.llm_client = llm_client

    @handle_errors
    def rerank(
        self,
        chunks: List[Dict[str, Any]],
        query: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Rerank chunks by relevance to the query.

        Args:
            chunks: List of chunks to rerank
            query: User question
            top_k: Number of top results to return

        Returns:
            Reranked chunks
        """

        if not chunks:
            return []

        # If there are already fewer chunks than requested,
        # no LLM reranking is necessary.
        if len(chunks) <= top_k:
            return chunks[:top_k]

        logger.info(
            f"Reranking {len(chunks)} chunks for query: {query}"
        )

        # Limit the number of candidates sent to the LLM.
        # This keeps the reranking call efficient.
        candidates = chunks[:8]

        # Build one prompt containing all candidate chunks.
        chunk_text = "\n\n".join(
            [
                f"CHUNK {i + 1}:\n{chunk['text'][:500]}"
                for i, chunk in enumerate(candidates)
            ]
        )

        prompt = f"""
You are a strict document retrieval reranker for a company
knowledge base.

Your task is to rank document chunks based on how useful they are
for answering the user's question ACCURATELY and COMPLETELY.

USER QUESTION:
{query}

DOCUMENT CHUNKS:
{chunk_text}

RANKING RULES:

1. Prefer chunks that contain DIRECT evidence needed to answer
   the user's question.

2. Prefer chunks containing specific rules, conditions, times,
   numbers, exceptions, requirements, or procedures.

3. If the question asks about a relationship between two or more
   rules, prefer chunks that contain the different rules needed
   to establish that relationship.

4. Do NOT rank a chunk highly merely because it contains similar
   keywords to the question.

5. Pay close attention to the exact meaning of terms such as:
   "core hours", "working hours", "flexible hours", "start time",
   "required", "allowed", "must", "may", and "optional".

6. Do NOT assume that two different time ranges, policies, or
   conditions mean the same thing.

7. If one chunk provides a general rule and another chunk provides
   a specific condition, exception, or clarification, prioritize
   both chunks when they are needed to answer the question.

8. Prefer evidence that allows the final answer to explain WHY
   something is allowed, required, prohibited, or true.

9. Do not make assumptions or introduce information that is not
   present in the document chunks.

10. The most useful chunks should collectively provide enough
    evidence for the final answer to be supported by the documents.

IMPORTANT:
The goal is NOT simply to find chunks containing the most matching
words. The goal is to identify the chunks that provide the strongest
documentary evidence for answering the user's exact question.

Return ONLY the chunk numbers in order of relevance,
from most relevant to least relevant.

Return each chunk number at most once.

Example:
3, 1, 5, 2, 4
"""

        try:
            # ONE LLM call for all candidate chunks.
            response = self.llm_client.generate(
                prompt,
                temperature=0.0
            )

            ranked_numbers = self._parse_ranked_chunks(
                response,
                len(candidates)
            )

            # Convert ranked chunk numbers into actual chunks.
            ranked_chunks = [
                candidates[index - 1]
                for index in ranked_numbers
                if 1 <= index <= len(candidates)
            ]

            # Add candidates that the LLM did not explicitly rank.
            # This prevents useful evidence from being completely lost
            # if the reranker returns an incomplete ranking.
            for chunk in candidates:
                if chunk not in ranked_chunks:
                    ranked_chunks.append(chunk)

            logger.info(
                f"Reranking complete, returning "
                f"{min(top_k, len(ranked_chunks))} chunks"
            )

            return ranked_chunks[:top_k]

        except Exception as e:
            logger.error(
                f"Error during reranking: {str(e)}"
            )

            # If reranking fails, fall back to the original
            # hybrid-search order instead of failing the query.
            return candidates[:top_k]

    def _parse_ranked_chunks(
        self,
        response: str,
        total_chunks: int
    ) -> List[int]:
        """
        Parse ranked chunk numbers from LLM response.

        Args:
            response: Raw LLM response
            total_chunks: Number of candidate chunks

        Returns:
            Ordered list of chunk numbers
        """

        if not response:
            return []

        # Extract only standalone integer values.
        numbers = re.findall(r"\b\d+\b", response)

        result = []

        for number in numbers:
            index = int(number)

            if (
                1 <= index <= total_chunks
                and index not in result
            ):
                result.append(index)

        return result