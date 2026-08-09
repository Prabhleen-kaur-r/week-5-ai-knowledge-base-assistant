"""
Hybrid search module combining semantic and keyword search.
"""
import logging
from typing import List, Dict, Any, Tuple
from collections import defaultdict

from rank_bm25 import BM25Okapi

from rag.vector_store import VectorStore
from rag.embeddings import EmbeddingGenerator
from utils.error_handler import handle_errors

logger = logging.getLogger(__name__)

class HybridSearch:
    """Combines semantic and keyword search for retrieval."""
    
    def __init__(self, vector_store: VectorStore, embedding_generator: EmbeddingGenerator,
                 semantic_weight: float = 0.6, keyword_weight: float = 0.4):
        """
        Initialize hybrid search.
        
        Args:
            vector_store: Vector store for semantic search
            embedding_generator: Embedding generator
            semantic_weight: Weight for semantic search scores
            keyword_weight: Weight for keyword search scores
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        self.bm25_index = None
        self._build_bm25_index()
        
        logger.info(f"Initialized HybridSearch (semantic_weight={semantic_weight})")
    
    def _build_bm25_index(self) -> None:
        """Build BM25 index from stored chunks."""
        chunks = self.vector_store.get_all_chunks()
        if chunks:
            tokenized_chunks = [chunk['text'].split() for chunk in chunks]
            self.bm25_index = BM25Okapi(tokenized_chunks)
            logger.info(f"Built BM25 index with {len(chunks)} chunks")
        else:
            logger.info("No chunks available for BM25 index")
    
    @handle_errors
    def search(self, queries: List[str], top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Perform hybrid search for multiple queries.
        
        Args:
            queries: List of search queries
            top_k: Number of results to return
            
        Returns:
            List of chunks with combined scores
        """
        if not queries:
            return []
        
        # Rebuild BM25 index if needed
        self._build_bm25_index()
        
        all_results = []
        
        for query in queries:
            results = self._search_single(query, top_k * 2)
            all_results.extend(results)
        
        # Combine results and deduplicate
        combined = self._combine_results(all_results, top_k)
        
        logger.info(f"Hybrid search returned {len(combined)} results")
        return combined
    
    def _search_single(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """
        Perform hybrid search for a single query.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of chunks with scores
        """
        # Semantic search
        query_embedding = self.embedding_generator.generate_query_embedding(query)
        semantic_results = self.vector_store.search(query_embedding, top_k)
        
        # Keyword search
        keyword_results = self._keyword_search(query, top_k)
        
        # Combine semantic and keyword results
        combined = self._combine_search_results(semantic_results, keyword_results)
        
        return combined
    
    def _keyword_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """
        Perform keyword search using BM25.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of chunks with BM25 scores
        """
        if not self.bm25_index or self.bm25_index.corpus_size == 0:
            return []
        
        tokenized_query = query.split()
        scores = self.bm25_index.get_scores(tokenized_query)
        
        # Get top scores
        chunks = self.vector_store.get_all_chunks()
        
        # Sort by score and take top_k
        scored_results = []
        for idx, score in enumerate(scores):
            if idx < len(chunks):
                result = chunks[idx].copy()
                result['keyword_score'] = float(score)
                scored_results.append(result)
        
        scored_results.sort(key=lambda x: x['keyword_score'], reverse=True)
        return scored_results[:top_k]
    
    def _combine_search_results(self, semantic: List[Dict], keyword: List[Dict]) -> List[Dict[str, Any]]:
        """
        Combine semantic and keyword search results.
        
        Args:
            semantic: Semantic search results
            keyword: Keyword search results
            
        Returns:
            Combined results with hybrid scores
        """
        # Normalize scores
        semantic_scores = self._normalize_scores(semantic, 'score')
        keyword_scores = self._normalize_scores(keyword, 'keyword_score')
        
        # Combine scores
        combined = {}
        
        for item in semantic_scores:
            chunk_id = item['metadata']['chunk_id']
            combined[chunk_id] = {
                'chunk': item,
                'semantic_score': item.get('normalized_score', 0),
                'keyword_score': 0,
                'hybrid_score': self.semantic_weight * item.get('normalized_score', 0)
            }
        
        for item in keyword_scores:
            chunk_id = item['metadata']['chunk_id']
            if chunk_id in combined:
                combined[chunk_id]['keyword_score'] = item.get('normalized_keyword_score', 0)
                combined[chunk_id]['hybrid_score'] += self.keyword_weight * item.get('normalized_keyword_score', 0)
            else:
                combined[chunk_id] = {
                    'chunk': item,
                    'semantic_score': 0,
                    'keyword_score': item.get('normalized_keyword_score', 0),
                    'hybrid_score': self.keyword_weight * item.get('normalized_keyword_score', 0)
                }
        
        # Convert to list and sort by hybrid score
        results = []
        for chunk_id, data in combined.items():
            result = data['chunk'].copy()
            result['hybrid_score'] = data['hybrid_score']
            result['semantic_score'] = data['semantic_score']
            result['keyword_score'] = data['keyword_score']
            results.append(result)
        
        results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        return results
    
    def _normalize_scores(self, results: List[Dict], score_key: str) -> List[Dict]:
        """
        Normalize scores to 0-1 range.
        
        Args:
            results: List of results with scores
            score_key: Key for the score value
            
        Returns:
            Results with normalized scores
        """
        if not results:
            return []
        
        # Extract scores
        scores = [item.get(score_key, 0) for item in results]
        max_score = max(scores) if scores else 1
        min_score = min(scores) if scores else 0
        
        # Normalize
        normalized = []
        for item in results:
            score = item.get(score_key, 0)
            if max_score - min_score > 0:
                norm_score = (score - min_score) / (max_score - min_score)
            else:
                norm_score = 0.5 if score > 0 else 0
            
            item['normalized_' + score_key] = norm_score
            normalized.append(item)
        
        return normalized
    
    def _combine_results(self, results: List[Dict], top_k: int) -> List[Dict[str, Any]]:
        """
        Combine and deduplicate results from multiple queries.
        
        Args:
            results: List of results
            top_k: Number of results to return
            
        Returns:
            Deduplicated and sorted results
        """
        # Deduplicate by chunk_id
        unique_results = {}
        for item in results:
            chunk_id = item['metadata']['chunk_id']
            if chunk_id not in unique_results or item.get('hybrid_score', 0) > unique_results[chunk_id].get('hybrid_score', 0):
                unique_results[chunk_id] = item
        
        # Sort by hybrid score
        sorted_results = sorted(
            unique_results.values(),
            key=lambda x: x.get('hybrid_score', 0),
            reverse=True
        )
        
        return sorted_results[:top_k]