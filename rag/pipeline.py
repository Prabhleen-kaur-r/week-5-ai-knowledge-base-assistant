"""
Main RAG pipeline orchestrating all components.
"""

import json  # ADDED: For JSON cleanup
import logging
from typing import List, Dict, Any, Optional

from rag.ingestion import DocumentIngestion
from rag.embeddings import EmbeddingGenerator
from rag.vector_store import VectorStore
from rag.query_transform import QueryTransformer
from rag.hybrid_search import HybridSearch
from rag.reranker import Reranker

from llm.client import GeminiClient
from llm.prompts import STRUCTURED_OUTPUT_PROMPT
from llm.structured_output import parse_structured_response

from guardrails.safety import InputGuardrails, OutputGuardrails
from utils.error_handler import handle_errors

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Main RAG pipeline orchestrator."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the RAG pipeline.

        Args:
            api_key: Gemini API key
        """

        self.llm_client = GeminiClient(api_key)

        self.embedding_generator = EmbeddingGenerator(api_key)

        self.ingestion = DocumentIngestion()

        self.vector_store = VectorStore()

        # Advanced RAG components retained for future use
        self.query_transformer = QueryTransformer(
            self.llm_client
        )

        self.hybrid_search = HybridSearch(
            self.vector_store,
            self.embedding_generator
        )

        self.reranker = Reranker(
            self.llm_client
        )

        self.document_count = 0
        self.chunk_count = 0

        logger.info("RAG Pipeline initialized")

    @handle_errors
    def ingest_documents(
        self,
        file_paths: List[str]
    ) -> Dict[str, Any]:
        """
        Ingest multiple documents into the knowledge base.

        Args:
            file_paths: List of file paths

        Returns:
            Statistics about the ingestion
        """

        all_chunks = []
        all_embeddings = []

        for file_path in file_paths:

            logger.info(
                f"Processing document: {file_path}"
            )

            chunks = self.ingestion.load_document(
                file_path
            )

            if not chunks:

                logger.warning(
                    f"No chunks extracted from {file_path}"
                )

                continue

            # Extract text for embedding
            texts = [
                chunk["text"]
                for chunk in chunks
            ]

            # Generate embeddings
            embeddings = (
                self.embedding_generator
                .generate_embeddings(texts)
            )

            # Store chunks and embeddings
            all_chunks.extend(chunks)
            all_embeddings.extend(embeddings)

            self.document_count += 1
            self.chunk_count += len(chunks)

            logger.info(
                f"Added {len(chunks)} chunks "
                f"from {file_path}"
            )

        # Add everything to vector store
        if all_chunks:

            self.vector_store.add_chunks(
                all_chunks,
                all_embeddings
            )

            # Rebuild BM25 index after ingestion
            self.hybrid_search._build_bm25_index()

        return {
            "documents_processed": self.document_count,
            "total_chunks": self.chunk_count,
            "status": "success"
        }

    @handle_errors
    def query(
        self,
        question: str,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Process a user query through the RAG pipeline.

        Fast RAG flow:

        1. Input guardrails
        2. Hybrid semantic + keyword search
        3. Select top chunks
        4. Generate structured answer with Gemini
        5. Parse structured response
        6. Output guardrails

        Args:
            question: User question
            top_k: Number of final chunks to use

        Returns:
            Structured response dictionary
        """

        logger.info(
            f"Processing query: {question}"
        )

        # ---------------------------------------------------------
        # 1. INPUT GUARDRAILS
        # ---------------------------------------------------------

        is_valid, message = InputGuardrails.check_query(
            question
        )

        if not is_valid:

            logger.warning(
                f"Guardrail triggered: {message}"
            )

            return {
                "answer": (
                    "I cannot process this query. "
                    "Please rephrase your question."
                ),
                "key_points": [
                    "Query rejected by guardrails"
                ],
                "confidence": "low",
                "sources": [],
                "error": message
            }

        # ---------------------------------------------------------
        # 2. HYBRID SEARCH
        # ---------------------------------------------------------
        #
        # Instead of using Gemini for query transformation,
        # search directly with the original question.
        #
        # HybridSearch already combines:
        #
        # - Semantic search
        # - BM25 keyword search
        #
        # This removes one Gemini API call.
        # ---------------------------------------------------------

        candidates = self.hybrid_search.search(
            [question],
            top_k=5
        )

        if not candidates:

            logger.warning(
                "No relevant documents found"
            )

            return {
                "answer": (
                    "I couldn't find any relevant "
                    "information in the knowledge base "
                    "to answer your question."
                ),
                "key_points": [
                    "No relevant documents found"
                ],
                "confidence": "low",
                "sources": []
            }

        # ---------------------------------------------------------
        # 3. SELECT TOP RESULTS
        # ---------------------------------------------------------
        #
        # Hybrid search already ranks the results using:
        #
        # semantic weight = 0.6
        # keyword weight = 0.4
        #
        # Therefore we can directly use the top results
        # without an additional LLM reranking call.
        # ---------------------------------------------------------

        retrieved_chunks = candidates[:top_k]

        logger.info(
            f"Using {len(retrieved_chunks)} retrieved "
            f"chunks for answer generation"
        )

        # ---------------------------------------------------------
        # 4. PREPARE CONTEXT
        # ---------------------------------------------------------

        context = "\n\n---\n\n".join(
            [
                (
                    f"Source: "
                    f"{chunk['metadata']['source']}\n"
                    f"{chunk['text']}"
                )
                for chunk in retrieved_chunks
            ]
        )

        # Get unique source filenames
        sources = list(
            dict.fromkeys(
                [
                    chunk["metadata"]["source"]
                    for chunk in retrieved_chunks
                ]
            )
        )

        # ---------------------------------------------------------
        # 5. GENERATE STRUCTURED OUTPUT
        # ---------------------------------------------------------

        prompt = STRUCTURED_OUTPUT_PROMPT.format(
            context=context,
            question=question
        )

        response = self.llm_client.generate(
            prompt,
            temperature=0.2,
            json_mode=True
        )

        # ---------------------------------------------------------
        # 6. PARSE STRUCTURED OUTPUT
        # ---------------------------------------------------------

        structured_response = (
            parse_structured_response(response)
        )

        # ============================================================
        # ADDED: Clean up JSON artifacts in the response
        # ============================================================
        if structured_response:
            # Clean up the answer
            if 'answer' in structured_response:
                answer = structured_response['answer']
                if isinstance(answer, str):
                    answer = answer.strip('"\'')
                    # If it looks like nested JSON, try to parse it
                    if answer.startswith('{') or answer.startswith('['):
                        try:
                            parsed = json.loads(answer)
                            if isinstance(parsed, dict) and 'answer' in parsed:
                                answer = parsed['answer']
                            elif isinstance(parsed, str):
                                answer = parsed
                        except:
                            pass
                    structured_response['answer'] = answer
            
            # Clean up key_points
            if 'key_points' in structured_response:
                points = structured_response['key_points']
                if isinstance(points, list):
                    cleaned = []
                    for point in points:
                        if isinstance(point, str):
                            point = point.strip('"\'')
                            if point and not point.startswith('{'):
                                cleaned.append(point)
                    structured_response['key_points'] = cleaned
                elif isinstance(points, str):
                    # If key_points is a string, convert to list
                    structured_response['key_points'] = [points.strip('"\'')]
            
            # Clean up confidence
            if 'confidence' in structured_response:
                confidence = structured_response['confidence']
                if isinstance(confidence, str):
                    confidence = confidence.strip('"\'')
                    if confidence.lower() in ['high', 'medium', 'low']:
                        structured_response['confidence'] = confidence.lower()
                    else:
                        structured_response['confidence'] = 'medium'
            
            # Clean up sources
            if 'sources' in structured_response:
                sources_list = structured_response['sources']
                if isinstance(sources_list, list):
                    cleaned = []
                    for source in sources_list:
                        if isinstance(source, str):
                            source = source.strip('"\'')
                            if source:
                                cleaned.append(source)
                    structured_response['sources'] = cleaned
                elif isinstance(sources_list, str):
                    structured_response['sources'] = [sources_list.strip('"\'')]

        # ---------------------------------------------------------
        # 7. ADD SOURCES AND RETRIEVED CHUNKS
        # ---------------------------------------------------------

        # Sources are determined by retrieval rather than
        # trusting the LLM to invent filenames.
        structured_response["sources"] = sources

        # Store retrieved chunks for the Streamlit UI.
        structured_response["retrieved_chunks"] = (
            retrieved_chunks
        )

        # ---------------------------------------------------------
        # 8. OUTPUT GUARDRAILS
        # ---------------------------------------------------------

        is_valid, message = (
            OutputGuardrails.check_response(
                structured_response
            )
        )

        if not is_valid:

            logger.warning(
                f"Output guardrail triggered: {message}"
            )

            structured_response["answer"] = (
                "I generated a response but it didn't "
                "pass quality checks. Please try "
                "rephrasing your question."
            )

            structured_response["confidence"] = "low"

        # ---------------------------------------------------------
        # 9. COMPLETE
        # ---------------------------------------------------------

        logger.info(
            "Query processing complete"
        )

        return structured_response

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the knowledge base.

        Returns:
            Dictionary with statistics
        """

        return {
            "documents": self.document_count,
            "chunks": self.chunk_count,
            "vector_dimension": (
                self.vector_store.dimension
            )
        }