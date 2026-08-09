"""
Evaluation module for assessing RAG pipeline performance.
"""
import logging
from typing import List, Dict, Any, Tuple

from rag.pipeline import RAGPipeline
from utils.error_handler import handle_errors

logger = logging.getLogger(__name__)

class RAGEvaluator:
    """Evaluates RAG pipeline performance."""
    
    def __init__(self, pipeline: RAGPipeline):
        """
        Initialize the evaluator.
        
        Args:
            pipeline: RAG pipeline to evaluate
        """
        self.pipeline = pipeline
    
    @handle_errors
    def evaluate(self, test_questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluate the pipeline on a set of test questions.
        
        Args:
            test_questions: List of dicts with 'question' and 'expected_answer'
            
        Returns:
            Evaluation results
        """
        results = []
        
        for test in test_questions:
            question = test['question']
            expected = test.get('expected_answer', '')
            
            # Query the pipeline
            response = self.pipeline.query(question)
            
            # Evaluate
            scores = self._evaluate_response(response, expected)
            results.append({
                'question': question,
                'expected': expected,
                'response': response,
                'scores': scores
            })
        
        # Calculate aggregate scores
        aggregate = self._aggregate_scores(results)
        
        return {
            'results': results,
            'aggregate': aggregate
        }
    
    def _evaluate_response(self, response: Dict[str, Any], expected: str) -> Dict[str, float]:
        """
        Evaluate a single response.
        
        Args:
            response: Pipeline response
            expected: Expected answer
            
        Returns:
            Dictionary of scores
        """
        scores = {
            'relevance': 0.0,
            'groundedness': 0.0,
            'source_correctness': 0.0,
            'structure_validity': 0.0
        }
        
        # Relevance (simplified: based on confidence)
        confidence = response.get('confidence', 'low')
        scores['relevance'] = {
            'high': 0.9,
            'medium': 0.6,
            'low': 0.3
        }.get(confidence, 0.3)
        
        # Groundedness: check if sources exist
        sources = response.get('sources', [])
        if sources and len(sources) > 0:
            scores['groundedness'] = 0.8
        else:
            scores['groundedness'] = 0.2
        
        # Source correctness: sources should be from knowledge base
        if sources:
            # Simple check: sources should be non-empty strings
            valid_sources = [s for s in sources if s and isinstance(s, str)]
            scores['source_correctness'] = min(1.0, len(valid_sources) / max(1, len(sources)))
        else:
            scores['source_correctness'] = 0.0
        
        # Structure validity: check required fields
        required_fields = ['answer', 'key_points', 'confidence', 'sources']
        present_fields = [f for f in required_fields if f in response]
        scores['structure_validity'] = len(present_fields) / len(required_fields)
        
        return scores
    
    def _aggregate_scores(self, results: List[Dict]) -> Dict[str, float]:
        """
        Aggregate scores across all test questions.
        
        Args:
            results: List of evaluation results
            
        Returns:
            Aggregate scores
        """
        if not results:
            return {}
        
        aggregate = {
            'relevance': 0.0,
            'groundedness': 0.0,
            'source_correctness': 0.0,
            'structure_validity': 0.0
        }
        
        for result in results:
            scores = result['scores']
            for key in aggregate:
                aggregate[key] += scores.get(key, 0.0)
        
        # Average
        for key in aggregate:
            aggregate[key] /= len(results)
        
        # Overall score
        aggregate['overall'] = sum(aggregate.values()) / len(aggregate)
        
        return aggregate