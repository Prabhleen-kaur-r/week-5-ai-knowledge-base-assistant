"""
Prompt testing module for comparing different prompt versions.
"""
import logging
from typing import List, Dict, Any

from rag.pipeline import RAGPipeline
from llm.prompts import get_prompt, STRUCTURED_OUTPUT_PROMPT
from evaluation.evaluator import RAGEvaluator
from utils.error_handler import handle_errors

logger = logging.getLogger(__name__)

class PromptTester:
    """Tests and compares different prompt versions."""
    
    def __init__(self, pipeline: RAGPipeline):
        """
        Initialize the prompt tester.
        
        Args:
            pipeline: RAG pipeline
        """
        self.pipeline = pipeline
        self.evaluator = RAGEvaluator(pipeline)
        self.prompt_versions = ['basic', 'grounded', 'strict']
    
    @handle_errors
    def test_prompts(self, test_questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Test different prompt versions.
        
        Args:
            test_questions: List of test questions
            
        Returns:
            Comparison results
        """
        results = {}
        
        for version in self.prompt_versions:
            logger.info(f"Testing prompt version: {version}")
            
            # Set the prompt
            self.pipeline.llm_client._prompt_version = version
            
            # Evaluate
            eval_results = self.evaluator.evaluate(test_questions)
            results[version] = {
                'aggregate_scores': eval_results['aggregate'],
                'individual_results': eval_results['results']
            }
        
        # Compare and rank
        comparison = self._compare_prompts(results)
        
        return {
            'prompt_results': results,
            'comparison': comparison,
            'best_prompt': max(comparison, key=lambda x: comparison[x]['overall_score'])
        }
    
    def _compare_prompts(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare prompt versions.
        
        Args:
            results: Evaluation results for each prompt
            
        Returns:
            Comparison scores
        """
        comparison = {}
        
        for version, data in results.items():
            scores = data['aggregate_scores']
            overall = scores.get('overall', 0)
            
            comparison[version] = {
                'overall_score': overall,
                'scores': scores,
                'rank': None  # Will be filled after sorting
            }
        
        # Rank prompts
        sorted_prompts = sorted(comparison.items(), key=lambda x: x[1]['overall_score'], reverse=True)
        for rank, (version, _) in enumerate(sorted_prompts, 1):
            comparison[version]['rank'] = rank
        
        return comparison
    
    def run_full_test(self, questions: List[str], expected_answers: List[str]) -> Dict[str, Any]:
        """
        Run a full prompt test suite.
        
        Args:
            questions: List of test questions
            expected_answers: List of expected answers
            
        Returns:
            Full test results
        """
        test_data = [
            {'question': q, 'expected_answer': a}
            for q, a in zip(questions, expected_answers)
        ]
        
        return self.test_prompts(test_data)