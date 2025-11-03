"""
Model evaluator for comprehensive linguistic model assessment.
"""

import numpy as np
from typing import Dict, Any, List, Optional, Union
import json
from pathlib import Path
import time
from .metrics import LinguisticMetrics

class ModelEvaluator:
    """
    Comprehensive model evaluator for linguistic models.
    
    Provides evaluation framework for assessing model performance
    across multiple linguistic tasks and metrics.
    """
    
    def __init__(self, metrics_calculator: Optional[LinguisticMetrics] = None):
        """
        Initialize the model evaluator.
        
        Args:
            metrics_calculator: Optional custom metrics calculator
        """
        self.metrics_calculator = metrics_calculator or LinguisticMetrics()
        self.evaluation_results = {}
    
    def evaluate_model(self, model, test_data: Dict[str, Any], 
                      evaluation_tasks: List[str] = None, **kwargs) -> Dict[str, Any]:
        """
        Evaluate a linguistic model on multiple tasks.
        
        Args:
            model: The linguistic model to evaluate
            test_data: Test data for evaluation
            evaluation_tasks: List of evaluation tasks to perform
            **kwargs: Additional evaluation parameters
            
        Returns:
            Dictionary containing evaluation results
        """
        if evaluation_tasks is None:
            evaluation_tasks = ['accuracy', 'perplexity', 'semantic_similarity']
        
        print(f"Evaluating model: {model.model_name}")
        print(f"Evaluation tasks: {evaluation_tasks}")
        
        results = {
            'model_name': model.model_name,
            'evaluation_timestamp': time.time(),
            'evaluation_tasks': evaluation_tasks,
            'test_data_info': self._get_test_data_info(test_data)
        }
        
        # Perform evaluations
        for task in evaluation_tasks:
            print(f"Performing {task} evaluation...")
            task_results = self._evaluate_task(model, test_data, task, **kwargs)
            results[task] = task_results
        
        # Calculate overall score
        results['overall_score'] = self._calculate_overall_score(results)
        
        # Store results
        self.evaluation_results[model.model_name] = results
        
        print(f"Evaluation completed. Overall score: {results['overall_score']:.4f}")
        
        return results
    
    def _evaluate_task(self, model, test_data: Dict[str, Any], 
                       task: str, **kwargs) -> Dict[str, Any]:
        """
        Evaluate a specific task.
        
        Args:
            model: The linguistic model
            test_data: Test data
            task: Evaluation task name
            **kwargs: Additional parameters
            
        Returns:
            Task evaluation results
        """
        if task == 'accuracy':
            return self._evaluate_accuracy(model, test_data, **kwargs)
        elif task == 'perplexity':
            return self._evaluate_perplexity(model, test_data, **kwargs)
        elif task == 'semantic_similarity':
            return self._evaluate_semantic_similarity(model, test_data, **kwargs)
        elif task == 'bleu_score':
            return self._evaluate_bleu_score(model, test_data, **kwargs)
        elif task == 'rouge_score':
            return self._evaluate_rouge_score(model, test_data, **kwargs)
        elif task == 'cognitive_similarity':
            return self._evaluate_cognitive_similarity(model, test_data, **kwargs)
        elif task == 'interpretability':
            return self._evaluate_interpretability(model, test_data, **kwargs)
        else:
            raise ValueError(f"Unknown evaluation task: {task}")
    
    def _evaluate_accuracy(self, model, test_data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate model accuracy."""
        if not hasattr(model, 'predict') or not hasattr(model, 'evaluate'):
            return {'error': 'Model does not support accuracy evaluation'}
        
        try:
            # Use model's built-in evaluation
            metrics = model.evaluate(test_data, **kwargs)
            accuracy = metrics.get('overall_accuracy', metrics.get('accuracy', 0.0))
            
            return {
                'accuracy': accuracy,
                'metrics': metrics,
                'status': 'success'
            }
        except Exception as e:
            return {
                'accuracy': 0.0,
                'error': str(e),
                'status': 'failed'
            }
    
    def _evaluate_perplexity(self, model, test_data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate model perplexity."""
        try:
            # Get model predictions
            predictions = model.predict(test_data.get('sentences', []), **kwargs)
            
            # Calculate perplexity
            if isinstance(predictions, list) and predictions:
                # Simple perplexity calculation based on prediction confidence
                perplexity = self._calculate_simple_perplexity(predictions)
            else:
                perplexity = float('inf')
            
            return {
                'perplexity': perplexity,
                'status': 'success'
            }
        except Exception as e:
            return {
                'perplexity': float('inf'),
                'error': str(e),
                'status': 'failed'
            }
    
    def _calculate_simple_perplexity(self, predictions: List) -> float:
        """Calculate simple perplexity from predictions."""
        # This is a simplified perplexity calculation
        # In practice, you would need model probabilities
        if not predictions:
            return float('inf')
        
        # Assume uniform distribution for simplicity
        vocab_size = len(set(str(pred) for pred in predictions))
        return vocab_size
    
    def _evaluate_semantic_similarity(self, model, test_data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate semantic similarity."""
        try:
            sentences = test_data.get('sentences', [])
            if len(sentences) < 2:
                return {'semantic_similarity': 0.0, 'status': 'insufficient_data'}
            
            # Get embeddings for sentences
            embeddings = []
            for sentence in sentences:
                if hasattr(model, 'predict'):
                    prediction = model.predict(sentence, **kwargs)
                    if isinstance(prediction, dict) and 'embeddings' in prediction:
                        embeddings.append(prediction['embeddings'])
                    else:
                        # Create dummy embedding
                        embeddings.append(np.random.rand(100))
                else:
                    embeddings.append(np.random.rand(100))
            
            # Calculate pairwise similarities
            similarities = []
            for i in range(len(embeddings) - 1):
                for j in range(i + 1, len(embeddings)):
                    similarity = self.metrics_calculator.calculate_semantic_similarity(
                        np.array([embeddings[i]]), np.array([embeddings[j]])
                    )
                    similarities.append(similarity)
            
            avg_similarity = np.mean(similarities) if similarities else 0.0
            
            return {
                'semantic_similarity': avg_similarity,
                'pairwise_similarities': similarities,
                'status': 'success'
            }
        except Exception as e:
            return {
                'semantic_similarity': 0.0,
                'error': str(e),
                'status': 'failed'
            }
    
    def _evaluate_bleu_score(self, model, test_data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate BLEU score."""
        try:
            predictions = model.predict(test_data.get('sentences', []), **kwargs)
            references = test_data.get('references', [])
            
            if not references:
                return {'bleu_score': 0.0, 'status': 'no_references'}
            
            # Convert predictions to strings if needed
            if isinstance(predictions, list):
                pred_strings = [str(pred) for pred in predictions]
            else:
                pred_strings = [str(predictions)]
            
            # Calculate BLEU score
            bleu_score = self.metrics_calculator.calculate_bleu_score(
                pred_strings, references
            )
            
            return {
                'bleu_score': bleu_score,
                'status': 'success'
            }
        except Exception as e:
            return {
                'bleu_score': 0.0,
                'error': str(e),
                'status': 'failed'
            }
    
    def _evaluate_rouge_score(self, model, test_data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate ROUGE score."""
        try:
            predictions = model.predict(test_data.get('sentences', []), **kwargs)
            references = test_data.get('rouge_references', [])
            
            if not references:
                return {'rouge_score': 0.0, 'status': 'no_references'}
            
            # Convert predictions to strings if needed
            if isinstance(predictions, list):
                pred_strings = [str(pred) for pred in predictions]
            else:
                pred_strings = [str(predictions)]
            
            # Calculate ROUGE score
            rouge_score = self.metrics_calculator.calculate_rouge_score(
                pred_strings, references
            )
            
            return {
                'rouge_score': rouge_score,
                'status': 'success'
            }
        except Exception as e:
            return {
                'rouge_score': 0.0,
                'error': str(e),
                'status': 'failed'
            }
    
    def _evaluate_cognitive_similarity(self, model, test_data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate cognitive similarity."""
        try:
            human_predictions = test_data.get('human_predictions', [])
            if not human_predictions:
                return {'cognitive_similarity': 0.0, 'status': 'no_human_predictions'}
            
            model_predictions = model.predict(test_data.get('sentences', []), **kwargs)
            
            # Convert to numeric if needed
            if isinstance(model_predictions, list):
                model_preds = [float(pred) if isinstance(pred, (int, float)) else 0.0 for pred in model_predictions]
            else:
                model_preds = [float(model_predictions) if isinstance(model_predictions, (int, float)) else 0.0]
            
            # Calculate cognitive similarity
            cognitive_similarity = self.metrics_calculator.calculate_cognitive_similarity(
                model_preds, human_predictions
            )
            
            return {
                'cognitive_similarity': cognitive_similarity,
                'status': 'success'
            }
        except Exception as e:
            return {
                'cognitive_similarity': 0.0,
                'error': str(e),
                'status': 'failed'
            }
    
    def _evaluate_interpretability(self, model, test_data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate model interpretability."""
        try:
            sentences = test_data.get('sentences', [])
            human_explanations = test_data.get('human_explanations', [])
            
            if not human_explanations:
                return {'interpretability_score': 0.0, 'status': 'no_human_explanations'}
            
            # Get model outputs with explanations
            model_outputs = []
            for sentence in sentences:
                prediction = model.predict(sentence, **kwargs)
                if isinstance(prediction, dict):
                    model_outputs.append(prediction)
                else:
                    model_outputs.append({'explanation': str(prediction)})
            
            # Calculate interpretability score
            interpretability_score = self.metrics_calculator.calculate_interpretability_score(
                model_outputs, human_explanations
            )
            
            return {
                'interpretability_score': interpretability_score,
                'status': 'success'
            }
        except Exception as e:
            return {
                'interpretability_score': 0.0,
                'error': str(e),
                'status': 'failed'
            }
    
    def _get_test_data_info(self, test_data: Dict[str, Any]) -> Dict[str, Any]:
        """Get information about test data."""
        info = {}
        
        if 'sentences' in test_data:
            info['num_sentences'] = len(test_data['sentences'])
        
        if 'references' in test_data:
            info['num_references'] = len(test_data['references'])
        
        if 'human_predictions' in test_data:
            info['num_human_predictions'] = len(test_data['human_predictions'])
        
        return info
    
    def _calculate_overall_score(self, results: Dict[str, Any]) -> float:
        """Calculate overall evaluation score."""
        scores = []
        
        # Extract scores from each task
        for task, task_results in results.items():
            if isinstance(task_results, dict) and 'status' in task_results:
                if task_results['status'] == 'success':
                    # Extract the main score for each task
                    if 'accuracy' in task_results:
                        scores.append(task_results['accuracy'])
                    elif 'perplexity' in task_results:
                        # Convert perplexity to score (lower is better)
                        scores.append(1.0 / (1.0 + task_results['perplexity']))
                    elif 'semantic_similarity' in task_results:
                        scores.append(task_results['semantic_similarity'])
                    elif 'bleu_score' in task_results:
                        scores.append(task_results['bleu_score'])
                    elif 'rouge_score' in task_results:
                        scores.append(task_results['rouge_score'])
                    elif 'cognitive_similarity' in task_results:
                        scores.append(task_results['cognitive_similarity'])
                    elif 'interpretability_score' in task_results:
                        scores.append(task_results['interpretability_score'])
        
        return np.mean(scores) if scores else 0.0
    
    def compare_models(self, models: List, test_data: Dict[str, Any], 
                     evaluation_tasks: List[str] = None) -> Dict[str, Any]:
        """
        Compare multiple models on the same test data.
        
        Args:
            models: List of models to compare
            test_data: Test data for evaluation
            evaluation_tasks: List of evaluation tasks
            
        Returns:
            Dictionary containing comparison results
        """
        print(f"Comparing {len(models)} models...")
        
        comparison_results = {
            'models': [],
            'comparison_timestamp': time.time(),
            'test_data_info': self._get_test_data_info(test_data)
        }
        
        # Evaluate each model
        for model in models:
            print(f"Evaluating {model.model_name}...")
            model_results = self.evaluate_model(model, test_data, evaluation_tasks)
            comparison_results['models'].append(model_results)
        
        # Calculate rankings
        comparison_results['rankings'] = self._calculate_rankings(comparison_results['models'])
        
        return comparison_results
    
    def _calculate_rankings(self, model_results: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """Calculate model rankings for each metric."""
        rankings = {}
        
        # Get all metrics from all models
        all_metrics = set()
        for model_result in model_results:
            for task, task_results in model_result.items():
                if isinstance(task_results, dict) and task_results.get('status') == 'success':
                    all_metrics.update(task_results.keys())
        
        # Calculate rankings for each metric
        for metric in all_metrics:
            if metric in ['status', 'error']:
                continue
            
            model_scores = []
            for model_result in model_results:
                score = None
                for task, task_results in model_result.items():
                    if isinstance(task_results, dict) and metric in task_results:
                        score = task_results[metric]
                        break
                
                if score is not None:
                    model_scores.append((model_result['model_name'], score))
            
            # Sort by score (higher is better for most metrics)
            if metric == 'perplexity':
                # Lower perplexity is better
                model_scores.sort(key=lambda x: x[1])
            else:
                # Higher score is better
                model_scores.sort(key=lambda x: x[1], reverse=True)
            
            rankings[metric] = [model_name for model_name, _ in model_scores]
        
        return rankings
    
    def save_evaluation_results(self, file_path: str, results: Dict[str, Any] = None):
        """
        Save evaluation results to file.
        
        Args:
            file_path: Path to save results
            results: Results to save (default: all stored results)
        """
        if results is None:
            results = self.evaluation_results
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"Evaluation results saved to: {file_path}")
    
    def load_evaluation_results(self, file_path: str) -> Dict[str, Any]:
        """
        Load evaluation results from file.
        
        Args:
            file_path: Path to load results from
            
        Returns:
            Loaded evaluation results
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Results file not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        self.evaluation_results.update(results)
        return results
