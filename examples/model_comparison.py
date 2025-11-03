"""
Model comparison example for the linguistic model framework.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data import CorpusProcessor, DataCollector
from src.models import HMMLinguisticModel, Word2VecLinguisticModel, RNNLinguisticModel, TransformerLinguisticModel
from src.evaluation import ModelEvaluator, LinguisticBenchmark
import json
import time
import numpy as np

class ModelComparisonExample:
    """
    Model comparison example demonstrating how to compare different linguistic models.
    """
    
    def __init__(self):
        """Initialize the model comparison example."""
        self.evaluator = ModelEvaluator()
        self.benchmark = LinguisticBenchmark()
        self.models = []
        self.comparison_results = {}
    
    def run_model_comparison(self):
        """Run a comprehensive model comparison."""
        print("=" * 60)
        print("LINGUISTIC MODEL COMPARISON EXAMPLE")
        print("=" * 60)
        
        # Step 1: Prepare data
        print("\n1. PREPARING DATA")
        print("-" * 30)
        self._prepare_comparison_data()
        
        # Step 2: Train models
        print("\n2. TRAINING MODELS")
        print("-" * 30)
        self._train_all_models()
        
        # Step 3: Evaluate models
        print("\n3. EVALUATING MODELS")
        print("-" * 30)
        self._evaluate_all_models()
        
        # Step 4: Compare models
        print("\n4. COMPARING MODELS")
        print("-" * 30)
        self._compare_models()
        
        # Step 5: Generate report
        print("\n5. GENERATING COMPARISON REPORT")
        print("-" * 30)
        self._generate_comparison_report()
        
        print("\n" + "=" * 60)
        print("MODEL COMPARISON COMPLETED!")
        print("=" * 60)
    
    def _prepare_comparison_data(self):
        """Prepare data for model comparison."""
        print("Creating comparison dataset...")
        
        # Create sample corpus
        data_collector = DataCollector()
        sample_corpus = data_collector.create_sample_corpus(size="large")
        
        # Process corpus
        corpus_processor = CorpusProcessor()
        corpus_data = corpus_processor.load_corpus("data/raw/sample_corpus.json")
        
        # Extract features
        features = corpus_processor.extract_linguistic_features(corpus_data)
        
        # Prepare training data
        self.training_data = {
            'sentences': corpus_data['sentences'],
            'pos_tags': corpus_data['pos_tags']
        }
        
        # Prepare test data
        self.test_data = {
            'sentences': [
                "The quick brown fox jumps over the lazy dog.",
                "Natural language processing is fascinating.",
                "Machine learning algorithms can understand language.",
                "Linguistic research helps us understand communication.",
                "Computational models simulate human language behavior."
            ],
            'pos_tags': [
                ["DT", "JJ", "JJ", "NN", "VBZ", "IN", "DT", "JJ", "NN", "."],
                ["JJ", "NN", "NN", "VBZ", "JJ", "."],
                ["NN", "NN", "NNS", "MD", "VB", "NN", "."],
                ["JJ", "NN", "VBZ", "PRP", "VB", "NN", "."],
                ["JJ", "NNS", "VBP", "JJ", "NN", "NN", "."]
            ]
        }
        
        print(f"Training data: {len(self.training_data['sentences'])} sentences")
        print(f"Test data: {len(self.test_data['sentences'])} sentences")
        print(f"Vocabulary size: {features['vocabulary']['vocabulary_size']}")
    
    def _train_all_models(self):
        """Train all linguistic models."""
        print("Training HMM model...")
        hmm_model = HMMLinguisticModel()
        hmm_start = time.time()
        hmm_results = hmm_model.train(self.training_data)
        hmm_time = time.time() - hmm_start
        print(f"HMM training completed in {hmm_time:.2f} seconds")
        
        print("Training Word2Vec model...")
        word2vec_model = Word2VecLinguisticModel()
        word2vec_start = time.time()
        word2vec_results = word2vec_model.train(self.training_data)
        word2vec_time = time.time() - word2vec_start
        print(f"Word2Vec training completed in {word2vec_time:.2f} seconds")
        
        print("Training RNN model...")
        rnn_model = RNNLinguisticModel()
        rnn_start = time.time()
        rnn_results = rnn_model.train(self.training_data, epochs=3)
        rnn_time = time.time() - rnn_start
        print(f"RNN training completed in {rnn_time:.2f} seconds")
        
        print("Training Transformer model...")
        transformer_model = TransformerLinguisticModel()
        transformer_start = time.time()
        transformer_results = transformer_model.train(self.training_data, epochs=2)
        transformer_time = time.time() - transformer_start
        print(f"Transformer training completed in {transformer_time:.2f} seconds")
        
        # Store models and training times
        self.models = [hmm_model, word2vec_model, rnn_model, transformer_model]
        self.training_times = {
            'HMM': hmm_time,
            'Word2Vec': word2vec_time,
            'RNN': rnn_time,
            'Transformer': transformer_time
        }
        
        print(f"\nAll models trained successfully!")
        print(f"Total training time: {sum(self.training_times.values()):.2f} seconds")
    
    def _evaluate_all_models(self):
        """Evaluate all models on test data."""
        print("Evaluating models on test data...")
        
        self.evaluation_results = {}
        
        for model in self.models:
            print(f"Evaluating {model.model_name}...")
            
            try:
                # Make predictions
                predictions = model.predict(self.test_data['sentences'])
                
                # Evaluate model
                metrics = model.evaluate(self.test_data)
                
                # Calculate additional metrics
                additional_metrics = self._calculate_additional_metrics(
                    model, self.test_data, predictions
                )
                
                # Combine metrics
                all_metrics = {**metrics, **additional_metrics}
                
                self.evaluation_results[model.model_name] = {
                    'predictions': predictions,
                    'metrics': all_metrics,
                    'status': 'success'
                }
                
                print(f"  {model.model_name} evaluation completed")
                
            except Exception as e:
                print(f"  Error evaluating {model.model_name}: {str(e)}")
                self.evaluation_results[model.model_name] = {
                    'error': str(e),
                    'status': 'failed'
                }
        
        print("All models evaluated!")
    
    def _calculate_additional_metrics(self, model, test_data, predictions):
        """Calculate additional metrics for model comparison."""
        metrics = {}
        
        # Calculate prediction time
        start_time = time.time()
        _ = model.predict(test_data['sentences'])
        prediction_time = time.time() - start_time
        metrics['prediction_time'] = prediction_time
        
        # Calculate model size (approximate)
        if hasattr(model, 'model_params'):
            metrics['model_size'] = len(str(model.model_params))
        else:
            metrics['model_size'] = 0
        
        # Calculate memory usage (approximate)
        metrics['memory_usage'] = self._estimate_memory_usage(model)
        
        return metrics
    
    def _estimate_memory_usage(self, model):
        """Estimate memory usage of the model."""
        # This is a simplified estimation
        if hasattr(model, 'vocabulary'):
            vocab_size = len(model.vocabulary)
            return vocab_size * 4  # Approximate bytes per word
        return 0
    
    def _compare_models(self):
        """Compare models and generate comparative analysis."""
        print("Generating comparative analysis...")
        
        comparison_results = {
            'training_times': self.training_times,
            'evaluation_metrics': {},
            'resource_usage': {}
        }
        
        for model_name, results in self.evaluation_results.items():
            if results['status'] == 'success':
                comparison_results['evaluation_metrics'][model_name] = {
                    'accuracy': results['metrics'].get('accuracy', 0),
                    'perplexity': results['metrics'].get('perplexity', 0),
                    'prediction_time': results['metrics'].get('prediction_time', 0),
                    'throughput': results['metrics'].get('throughput_sentences_per_sec', 0),
                    'memory_usage': results['metrics'].get('memory_usage_mb', 0)
                }
                comparison_results['resource_usage'][model_name] = {
                    'cpu_usage': results['metrics'].get('cpu_usage_percent', 0),
                    'training_time': self.training_times[model_name]
                }
        
        self.comparison_results = comparison_results
        
        print("Enhanced comparative analysis completed!")
    
    def _generate_comparison_report(self):
        """Generate a comprehensive comparison report."""
        print("Generating comparison report...")
        
        report = {
            'comparison_timestamp': time.time(),
            'models_compared': [model.model_name for model in self.models],
            'test_data_info': {
                'num_sentences': len(self.test_data['sentences']),
                'num_pos_tags': len(self.test_data['pos_tags'])
            },
            'training_times': self.training_times,
            'evaluation_results': self.evaluation_results,
            'comparison_results': self.comparison_results
        }
        
        # Generate summary statistics
        summary = self._generate_summary_statistics()
        report['summary'] = summary
        
        # Save report
        with open("results/model_comparison_report.json", 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print("Comparison report saved to results/model_comparison_report.json")
        
        # Print summary
        self._print_comparison_summary(summary)
    
    def _generate_summary_statistics(self):
        """Generate summary statistics for the comparison."""
        summary = {
            'best_accuracy': {'model': None, 'score': 0.0},
            'fastest_training': {'model': None, 'time': float('inf')},
            'fastest_prediction': {'model': None, 'time': float('inf')},
            'most_efficient': {'model': None, 'score': 0.0},
            'overall_rankings': {}
        }
        
        # Find best accuracy
        for model_name, results in self.evaluation_results.items():
            if results.get('status') == 'success':
                metrics = results.get('metrics', {})
                accuracy = metrics.get('overall_accuracy', 0.0)
                if accuracy > summary['best_accuracy']['score']:
                    summary['best_accuracy'] = {'model': model_name, 'score': accuracy}
        
        # Find fastest training
        for model_name, training_time in self.training_times.items():
            if training_time < summary['fastest_training']['time']:
                summary['fastest_training'] = {'model': model_name, 'time': training_time}
        
        # Find fastest prediction
        for model_name, results in self.evaluation_results.items():
            if results.get('status') == 'success':
                metrics = results.get('metrics', {})
                prediction_time = metrics.get('prediction_time', float('inf'))
                if prediction_time < summary['fastest_prediction']['time']:
                    summary['fastest_prediction'] = {'model': model_name, 'time': prediction_time}
        
        # Find most efficient
        efficiency_scores = self.comparison_results.get('efficiency_scores', {})
        for model_name, score in efficiency_scores.items():
            if score > summary['most_efficient']['score']:
                summary['most_efficient'] = {'model': model_name, 'score': score}
        
        # Overall rankings
        if 'rankings' in self.comparison_results:
            summary['overall_rankings'] = self.comparison_results['rankings']
        
        return summary
    
    def _print_comparison_summary(self, summary):
        """Print a summary of the comparison results."""
        print("\n" + "=" * 60)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 60)
        
        print(f"\nBest Accuracy:")
        print(f"  Model: {summary['best_accuracy']['model']}")
        print(f"  Score: {summary['best_accuracy']['score']:.3f}")
        
        print(f"\nFastest Training:")
        print(f"  Model: {summary['fastest_training']['model']}")
        print(f"  Time: {summary['fastest_training']['time']:.2f} seconds")
        
        print(f"\nFastest Prediction:")
        print(f"  Model: {summary['fastest_prediction']['model']}")
        print(f"  Time: {summary['fastest_prediction']['time']:.4f} seconds")
        
        print(f"\nMost Efficient:")
        print(f"  Model: {summary['most_efficient']['model']}")
        print(f"  Score: {summary['most_efficient']['score']:.6f}")
        
        print(f"\nOverall Rankings:")
        for metric, rankings in summary['overall_rankings'].items():
            print(f"  {metric}: {rankings}")
        
        print("\n" + "=" * 60)
    
    def run_benchmark_comparison(self):
        """Run a benchmark comparison of models."""
        print("=" * 60)
        print("BENCHMARK MODEL COMPARISON")
        print("=" * 60)
        
        # Create benchmark
        benchmark = LinguisticBenchmark()
        benchmark.create_standard_benchmark()
        
        # Run benchmark
        benchmark_results = benchmark.run_benchmark(
            self.models,
            benchmark_tasks=['pos_tagging', 'semantic_similarity'],
            benchmark_datasets=['pos_tagging']
        )
        
        # Save benchmark results
        benchmark.save_benchmark_results("results/benchmark_comparison.json")
        
        print("Benchmark comparison completed!")
        print(f"Results saved to results/benchmark_comparison.json")
        
        # Print benchmark summary
        if 'scores' in benchmark_results:
            print("\nBenchmark Scores:")
            for model_name, score in benchmark_results['scores']['model_scores'].items():
                print(f"  {model_name}: {score:.3f}")
            
            if 'best_model' in benchmark_results['scores']:
                print(f"\nBest Model: {benchmark_results['scores']['best_model']}")

def main():
    """Main function to run the model comparison example."""
    example = ModelComparisonExample()
    
    print("Linguistic Model Framework - Model Comparison Example")
    print("Choose an option:")
    print("1. Run comprehensive model comparison")
    print("2. Run benchmark comparison")
    
    choice = input("Enter your choice (1 or 2): ").strip()
    
    if choice == "1":
        example.run_model_comparison()
    elif choice == "2":
        example.run_benchmark_comparison()
    else:
        print("Invalid choice. Running comprehensive comparison...")
        example.run_model_comparison()

if __name__ == "__main__":
    main()
