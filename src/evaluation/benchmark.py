"""
Linguistic benchmark for standardized model evaluation.
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import json
from pathlib import Path
import time
from .evaluator import ModelEvaluator
from .metrics import LinguisticMetrics

class LinguisticBenchmark:
    """
    Standardized benchmark for linguistic model evaluation.
    
    Provides standardized evaluation tasks and datasets for
    comparing linguistic models across different capabilities.
    """
    
    def __init__(self, benchmark_name: str = "LinguisticBenchmark"):
        """
        Initialize the linguistic benchmark.
        
        Args:
            benchmark_name: Name of the benchmark
        """
        self.benchmark_name = benchmark_name
        self.evaluator = ModelEvaluator()
        self.benchmark_tasks = {}
        self.benchmark_datasets = {}
        self.benchmark_results = {}
    
    def add_benchmark_task(self, task_name: str, task_config: Dict[str, Any]):
        """
        Add a benchmark task.
        
        Args:
            task_name: Name of the task
            task_config: Configuration for the task
        """
        self.benchmark_tasks[task_name] = task_config
        print(f"Added benchmark task: {task_name}")
    
    def add_benchmark_dataset(self, dataset_name: str, dataset_config: Dict[str, Any]):
        """
        Add a benchmark dataset.
        
        Args:
            dataset_name: Name of the dataset
            dataset_config: Configuration for the dataset
        """
        self.benchmark_datasets[dataset_name] = dataset_config
        print(f"Added benchmark dataset: {dataset_name}")
    
    def run_benchmark(self, models: List, benchmark_tasks: List[str] = None, 
                     benchmark_datasets: List[str] = None) -> Dict[str, Any]:
        """
        Run the linguistic benchmark on specified models.
        
        Args:
            models: List of models to benchmark
            benchmark_tasks: List of tasks to run
            benchmark_datasets: List of datasets to use
            
        Returns:
            Benchmark results
        """
        print(f"Running {self.benchmark_name} benchmark...")
        print(f"Models: {[model.model_name for model in models]}")
        
        if benchmark_tasks is None:
            benchmark_tasks = list(self.benchmark_tasks.keys())
        
        if benchmark_datasets is None:
            benchmark_datasets = list(self.benchmark_datasets.keys())
        
        benchmark_results = {
            'benchmark_name': self.benchmark_name,
            'benchmark_timestamp': time.time(),
            'models': [model.model_name for model in models],
            'tasks': benchmark_tasks,
            'datasets': benchmark_datasets,
            'results': {}
        }
        
        # Run benchmark for each task and dataset combination
        for task_name in benchmark_tasks:
            if task_name not in self.benchmark_tasks:
                print(f"Warning: Task {task_name} not found in benchmark tasks")
                continue
            
            task_config = self.benchmark_tasks[task_name]
            benchmark_results['results'][task_name] = {}
            
            for dataset_name in benchmark_datasets:
                if dataset_name not in self.benchmark_datasets:
                    print(f"Warning: Dataset {dataset_name} not found in benchmark datasets")
                    continue
                
                dataset_config = self.benchmark_datasets[dataset_name]
                
                print(f"Running task: {task_name} on dataset: {dataset_name}")
                
                # Load dataset
                test_data = self._load_dataset(dataset_name, dataset_config)
                
                # Run benchmark for each model
                task_results = {}
                for model in models:
                    print(f"  Evaluating {model.model_name}...")
                    
                    try:
                        # Run specific task evaluation
                        model_results = self._run_task_evaluation(
                            model, task_name, task_config, test_data
                        )
                        task_results[model.model_name] = model_results
                    except Exception as e:
                        print(f"  Error evaluating {model.model_name}: {str(e)}")
                        task_results[model.model_name] = {
                            'error': str(e),
                            'status': 'failed'
                        }
                
                benchmark_results['results'][task_name][dataset_name] = task_results
        
        # Calculate benchmark scores
        benchmark_results['scores'] = self._calculate_benchmark_scores(benchmark_results)
        
        # Store results
        self.benchmark_results = benchmark_results
        
        print("Benchmark completed successfully!")
        return benchmark_results
    
    def _load_dataset(self, dataset_name: str, dataset_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Load a benchmark dataset.
        
        Args:
            dataset_name: Name of the dataset
            dataset_config: Dataset configuration
            
        Returns:
            Loaded dataset
        """
        # This is a simplified dataset loading
        # In practice, you would load from actual data files
        
        if dataset_name == "pos_tagging":
            return {
                'sentences': [
                    "The quick brown fox jumps over the lazy dog.",
                    "Natural language processing is fascinating.",
                    "Machine learning algorithms can understand language."
                ],
                'pos_tags': [
                    ["DT", "JJ", "JJ", "NN", "VBZ", "IN", "DT", "JJ", "NN", "."],
                    ["JJ", "NN", "NN", "VBZ", "JJ", "."],
                    ["NN", "NN", "NNS", "MD", "VB", "NN", "."]
                ]
            }
        
        elif dataset_name == "sentiment_analysis":
            return {
                'sentences': [
                    "I love this movie!",
                    "This is terrible.",
                    "The weather is okay."
                ],
                'sentiments': ["positive", "negative", "neutral"]
            }
        
        elif dataset_name == "text_generation":
            return {
                'prompts': [
                    "The future of AI is",
                    "In a world where",
                    "The most important thing is"
                ],
                'references': [
                    "The future of AI is bright and promising.",
                    "In a world where technology advances rapidly.",
                    "The most important thing is to stay curious."
                ]
            }
        
        else:
            # Default dataset
            return {
                'sentences': [
                    "This is a test sentence.",
                    "Another example for evaluation.",
                    "Linguistic models are important."
                ]
            }
    
    def _run_task_evaluation(self, model, task_name: str, task_config: Dict[str, Any], 
                           test_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run evaluation for a specific task.
        
        Args:
            model: Model to evaluate
            task_name: Name of the task
            task_config: Task configuration
            test_data: Test data
            
        Returns:
            Task evaluation results
        """
        if task_name == "pos_tagging":
            return self._evaluate_pos_tagging(model, test_data, task_config)
        elif task_name == "sentiment_analysis":
            return self._evaluate_sentiment_analysis(model, test_data, task_config)
        elif task_name == "text_generation":
            return self._evaluate_text_generation(model, test_data, task_config)
        elif task_name == "semantic_similarity":
            return self._evaluate_semantic_similarity(model, test_data, task_config)
        else:
            return {'error': f'Unknown task: {task_name}', 'status': 'failed'}
    
    def _evaluate_pos_tagging(self, model, test_data: Dict[str, Any], 
                            task_config: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate POS tagging task."""
        try:
            sentences = test_data.get('sentences', [])
            true_tags = test_data.get('pos_tags', [])
            
            if not sentences or not true_tags:
                return {'error': 'Missing sentences or POS tags', 'status': 'failed'}
            
            # Get model predictions
            predictions = model.predict(sentences)
            
            # Calculate accuracy
            total_tokens = 0
            correct_tokens = 0
            
            for true_tag_sequence, pred_tag_sequence in zip(true_tags, predictions):
                for true_tag, pred_tag in zip(true_tag_sequence, pred_tag_sequence):
                    total_tokens += 1
                    if true_tag == pred_tag:
                        correct_tokens += 1
            
            accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0.0
            
            return {
                'accuracy': accuracy,
                'total_tokens': total_tokens,
                'correct_tokens': correct_tokens,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
    
    def _evaluate_sentiment_analysis(self, model, test_data: Dict[str, Any], 
                                    task_config: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate sentiment analysis task."""
        try:
            sentences = test_data.get('sentences', [])
            true_sentiments = test_data.get('sentiments', [])
            
            if not sentences or not true_sentiments:
                return {'error': 'Missing sentences or sentiments', 'status': 'failed'}
            
            # Get model predictions
            predictions = model.predict(sentences)
            
            # Calculate accuracy
            correct = sum(1 for pred, truth in zip(predictions, true_sentiments) if pred == truth)
            accuracy = correct / len(predictions) if predictions else 0.0
            
            return {
                'accuracy': accuracy,
                'total_sentences': len(sentences),
                'correct_predictions': correct,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
    
    def _evaluate_text_generation(self, model, test_data: Dict[str, Any], 
                                task_config: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate text generation task."""
        try:
            prompts = test_data.get('prompts', [])
            references = test_data.get('references', [])
            
            if not prompts:
                return {'error': 'Missing prompts', 'status': 'failed'}
            
            # Get model predictions
            predictions = model.predict(prompts)
            
            # Calculate BLEU score if references are available
            bleu_score = 0.0
            if references:
                from .metrics import LinguisticMetrics
                metrics = LinguisticMetrics()
                bleu_score = metrics.calculate_bleu_score(predictions, references)
            
            return {
                'bleu_score': bleu_score,
                'num_prompts': len(prompts),
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
    
    def _evaluate_semantic_similarity(self, model, test_data: Dict[str, Any], 
                                     task_config: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate semantic similarity task."""
        try:
            sentences = test_data.get('sentences', [])
            
            if len(sentences) < 2:
                return {'error': 'Need at least 2 sentences for similarity', 'status': 'failed'}
            
            # Get model predictions/embeddings
            predictions = model.predict(sentences)
            
            # Calculate pairwise similarities
            similarities = []
            for i in range(len(sentences) - 1):
                for j in range(i + 1, len(sentences)):
                    # Simple similarity calculation
                    similarity = self._calculate_simple_similarity(
                        sentences[i], sentences[j]
                    )
                    similarities.append(similarity)
            
            avg_similarity = np.mean(similarities) if similarities else 0.0
            
            return {
                'semantic_similarity': avg_similarity,
                'pairwise_similarities': similarities,
                'status': 'success'
            }
        except Exception as e:
            return {'error': str(e), 'status': 'failed'}
    
    def _calculate_simple_similarity(self, text1: str, text2: str) -> float:
        """Calculate simple text similarity."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_benchmark_scores(self, benchmark_results: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate overall benchmark scores."""
        scores = {}
        
        # Calculate scores for each model
        model_scores = {}
        for model_name in benchmark_results['models']:
            model_scores[model_name] = []
        
        # Aggregate scores from all tasks and datasets
        for task_name, task_results in benchmark_results['results'].items():
            for dataset_name, dataset_results in task_results.items():
                for model_name, model_result in dataset_results.items():
                    if model_result.get('status') == 'success':
                        # Extract main score
                        if 'accuracy' in model_result:
                            model_scores[model_name].append(model_result['accuracy'])
                        elif 'bleu_score' in model_result:
                            model_scores[model_name].append(model_result['bleu_score'])
                        elif 'semantic_similarity' in model_result:
                            model_scores[model_name].append(model_result['semantic_similarity'])
        
        # Calculate average scores
        for model_name, scores_list in model_scores.items():
            scores[model_name] = np.mean(scores_list) if scores_list else 0.0
        
        # Calculate rankings
        sorted_models = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        rankings = {model_name: rank + 1 for rank, (model_name, _) in enumerate(sorted_models)}
        
        return {
            'model_scores': scores,
            'rankings': rankings,
            'best_model': sorted_models[0][0] if sorted_models else None
        }
    
    def save_benchmark_results(self, file_path: str, results: Dict[str, Any] = None):
        """
        Save benchmark results to file.
        
        Args:
            file_path: Path to save results
            results: Results to save (default: stored results)
        """
        if results is None:
            results = self.benchmark_results
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # JSON default to handle numpy types
        def _json_default(o):
            try:
                import numpy as np  # local import to avoid hard dep at import time
                if isinstance(o, (np.floating,)):
                    return float(o)
                if isinstance(o, (np.integer,)):
                    return int(o)
                if isinstance(o, (np.ndarray,)):
                    return o.tolist()
            except Exception:
                pass
            return str(o)

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=_json_default)
        
        print(f"Benchmark results saved to: {file_path}")
    
    def load_benchmark_results(self, file_path: str) -> Dict[str, Any]:
        """
        Load benchmark results from file.
        
        Args:
            file_path: Path to load results from
            
        Returns:
            Loaded benchmark results
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Results file not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        self.benchmark_results = results
        return results
    
    def create_standard_benchmark(self):
        """Create a standard linguistic benchmark."""
        # Add standard tasks
        self.add_benchmark_task("pos_tagging", {
            'description': 'Part-of-speech tagging evaluation',
            'metrics': ['accuracy'],
            'evaluation_type': 'classification'
        })
        
        self.add_benchmark_task("sentiment_analysis", {
            'description': 'Sentiment analysis evaluation',
            'metrics': ['accuracy'],
            'evaluation_type': 'classification'
        })
        
        self.add_benchmark_task("text_generation", {
            'description': 'Text generation evaluation',
            'metrics': ['bleu_score'],
            'evaluation_type': 'generation'
        })
        
        self.add_benchmark_task("semantic_similarity", {
            'description': 'Semantic similarity evaluation',
            'metrics': ['semantic_similarity'],
            'evaluation_type': 'similarity'
        })
        
        # Add standard datasets
        self.add_benchmark_dataset("pos_tagging", {
            'description': 'POS tagging dataset',
            'data_type': 'sequence_labeling'
        })
        
        self.add_benchmark_dataset("sentiment_analysis", {
            'description': 'Sentiment analysis dataset',
            'data_type': 'classification'
        })
        
        self.add_benchmark_dataset("text_generation", {
            'description': 'Text generation dataset',
            'data_type': 'generation'
        })
        
        print("Standard linguistic benchmark created successfully!")
