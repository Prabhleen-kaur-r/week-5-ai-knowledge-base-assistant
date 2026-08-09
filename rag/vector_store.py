"""
Vector store module using FAISS.
"""
import os
import pickle
import logging
from typing import List, Dict, Any

import numpy as np
import faiss

from utils.error_handler import VectorStoreError, handle_errors

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS-based vector store for document chunks."""

    def __init__(self, dimension: int = 768):
        """
        Initialize the vector store.

        Args:
            dimension: Default dimension of embedding vectors.
                       The actual dimension is detected automatically
                       when embeddings are first added.
        """
        self.dimension = dimension
        self.index = None
        self.chunks = []
        self.embeddings = []
        self.persist_path = None

        logger.info(f"Initialized VectorStore with dimension={dimension}")

    @handle_errors
    def add_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]]
    ) -> None:
        """
        Add chunks with their embeddings to the store.

        The FAISS index dimension is automatically determined from
        the first batch of embeddings.
        """
        if not chunks or not embeddings:
            raise VectorStoreError("No chunks or embeddings to add")

        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                "Number of chunks and embeddings don't match"
            )

        # Convert embeddings to numpy array
        emb_array = np.array(embeddings).astype("float32")

        # Automatically detect the actual embedding dimension
        actual_dimension = emb_array.shape[1]

        if self.index is None:
            self.dimension = actual_dimension

            logger.info(
                f"Creating FAISS index with embedding dimension="
                f"{self.dimension}"
            )

            self.index = faiss.IndexFlatIP(self.dimension)

        # Safety check
        if actual_dimension != self.dimension:
            raise VectorStoreError(
                f"Embedding dimension mismatch: "
                f"expected {self.dimension}, "
                f"received {actual_dimension}"
            )

        # Normalize for cosine similarity
        faiss.normalize_L2(emb_array)

        # Add embeddings to FAISS index
        self.index.add(emb_array)

        # Store chunks and embeddings
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)

        logger.info(
            f"Added {len(chunks)} chunks to vector store "
            f"(total: {len(self.chunks)})"
        )

    @handle_errors
    def search(
        self,
        query_embedding: List[float],
        k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks.

        Args:
            query_embedding: Query embedding vector
            k: Number of results to return

        Returns:
            List of chunks with similarity scores
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # Convert query embedding to numpy array
        q = np.array([query_embedding]).astype("float32")

        # Check query dimension
        if q.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Query embedding dimension mismatch: "
                f"expected {self.dimension}, "
                f"received {q.shape[1]}"
            )

        # Normalize for cosine similarity
        faiss.normalize_L2(q)

        # Search
        distances, indices = self.index.search(
            q,
            min(k, self.index.ntotal)
        )

        # Get chunks with scores
        results = []

        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx].copy()
                chunk["score"] = float(dist)
                results.append(chunk)

        logger.info(f"Search returned {len(results)} results")

        return results

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Get all chunks in the store."""
        return self.chunks

    def clear(self) -> None:
        """Clear the vector store."""
        self.index = None
        self.chunks = []
        self.embeddings = []

        logger.info("Vector store cleared")

    def persist(self, path: str) -> None:
        """
        Persist the vector store to disk.

        Args:
            path: Path to save the store.
        """
        try:
            data = {
                "dimension": self.dimension,
                "chunks": self.chunks,
                "embeddings": self.embeddings,
            }

            with open(path, "wb") as f:
                pickle.dump(data, f)

            # Save FAISS index separately
            if self.index is not None:
                faiss.write_index(
                    self.index,
                    f"{path}.index"
                )

            self.persist_path = path

            logger.info(
                f"Vector store persisted to {path}"
            )

        except Exception as e:
            raise VectorStoreError(
                f"Failed to persist vector store: {str(e)}"
            )

    def load(self, path: str) -> None:
        """
        Load a persisted vector store from disk.

        Args:
            path: Path to load the store from.
        """
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)

            self.dimension = data["dimension"]
            self.chunks = data["chunks"]
            self.embeddings = data["embeddings"]

            # Load existing FAISS index
            index_path = f"{path}.index"

            if os.path.exists(index_path):
                self.index = faiss.read_index(index_path)

            else:
                # Rebuild index if no FAISS index exists
                self.index = faiss.IndexFlatIP(
                    self.dimension
                )

                if self.embeddings:
                    emb_array = np.array(
                        self.embeddings
                    ).astype("float32")

                    faiss.normalize_L2(emb_array)
                    self.index.add(emb_array)

            self.persist_path = path

            logger.info(
                f"Vector store loaded from {path} "
                f"({len(self.chunks)} chunks)"
            )

        except Exception as e:
            raise VectorStoreError(
                f"Failed to load vector store: {str(e)}"
            )