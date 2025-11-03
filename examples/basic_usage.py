"""
Basic usage example for the linguistic model framework.
"""

import sys
import os
import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data import CorpusProcessor, DataCollector, TextPreprocessor
from src.models import HMMLinguisticModel, Word2VecLinguisticModel, RNNLinguisticModel
from src.evaluation import ModelEvaluator, LinguisticBenchmark
import json
import numpy as np

class BasicUsageExample:
    """
    Basic usage example demonstrating the linguistic model framework.
    """
    
    def __init__(self):
        """Initialize the basic usage example."""
        self.corpus_processor = CorpusProcessor()
        self.data_collector = DataCollector()
        self.text_preprocessor = TextPreprocessor()
        self.evaluator = ModelEvaluator()
    
    def run_complete_example(self):
        """Run a complete example of the linguistic model framework."""
        print("=" * 60)
        print("LINGUISTIC MODEL FRAMEWORK - BASIC USAGE EXAMPLE")
        print("=" * 60)
        
        # Step 1: Data Collection
        print("\n1. DATA COLLECTION")
        print("-" * 30)
        self._demonstrate_data_collection()
        
        # Step 2: Data Processing
        print("\n2. DATA PROCESSING")
        print("-" * 30)
        self._demonstrate_data_processing()
        
        # Step 3: Model Training
        print("\n3. MODEL TRAINING")
        print("-" * 30)
        self._demonstrate_model_training()
        
        # Step 4: Model Evaluation
        print("\n4. MODEL EVALUATION")
        print("-" * 30)
        self._demonstrate_model_evaluation()
        
        # Step 5: Results Analysis
        print("\n5. RESULTS ANALYSIS")
        print("-" * 30)
        self._demonstrate_results_analysis()
        
        print("\n" + "=" * 60)
        print("EXAMPLE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
    
    def _demonstrate_data_collection(self):
        """Demonstrate data collection capabilities."""
        print("Creating sample corpus...")
        
        # Create sample corpus
        sample_corpus = self.data_collector.create_sample_corpus(size="medium")
        
        print(f"Sample corpus created with {len(sample_corpus['sources'])} sentences")
        print(f"Total text length: {len(sample_corpus['text'])} characters")
        
        # Save sample corpus
        self.data_collector.save_collected_data(sample_corpus, "sample_corpus.json")
        
        print("Sample corpus saved to data/raw/sample_corpus.json")
    
    def _demonstrate_data_processing(self):
        """Demonstrate data processing capabilities."""
        print("Processing sample corpus...")
        
        # Load and process corpus
        corpus_data = self.corpus_processor.load_corpus("data/raw/sample_corpus.json")
        
        # Extract linguistic features
        features = self.corpus_processor.extract_linguistic_features(corpus_data)
        
        print("Linguistic features extracted:")
        print(f"  Vocabulary size: {features['vocabulary']['vocabulary_size']}")
        print(f"  Type-token ratio: {features['vocabulary']['type_token_ratio']:.3f}")
        print(f"  Average word length: {features['vocabulary']['average_word_length']:.2f}")
        
        # Preprocess text
        preprocessed = self.text_preprocessor.preprocess_pipeline(
            corpus_data['text'],
            clean=True,
            tokenize=True,
            remove_stopwords=True,
            lemmatize=True
        )
        
        print(f"Preprocessed text: {len(preprocessed['lemmatized_words'])} tokens")
        
        # Save processed data
        self.corpus_processor.save_processed_corpus(corpus_data, "data/processed/corpus_processed.json")
        
        print("Processed corpus saved to data/processed/corpus_processed.json")
    
    def _demonstrate_model_training(self):
        """Demonstrate model training capabilities."""
        print("Training linguistic models...")
        
        # Load processed data
        with open("data/processed/corpus_processed.json", 'r', encoding='utf-8') as f:
            corpus_data = json.load(f)
        
        # Prepare training data with per-sentence POS tags
        sentences = corpus_data['sentences']
        pos_tags_sequences = []
        for s in sentences:
            tokens = word_tokenize(s)
            tags = [t for _, t in pos_tag(tokens)]
            pos_tags_sequences.append(tags)
        training_data = {
            'sentences': sentences,
            'pos_tags': pos_tags_sequences
        }
        
        # Train HMM model
        print("Training HMM model...")
        hmm_model = HMMLinguisticModel()
        hmm_results = hmm_model.train(training_data)
        print(f"HMM model trained: {hmm_results['status']}")
        
        # Train Word2Vec model
        print("Training Word2Vec model...")
        word2vec_model = Word2VecLinguisticModel()
        word2vec_results = word2vec_model.train(training_data)
        print(f"Word2Vec model trained: {word2vec_results['status']}")
        
        # Train RNN model
        print("Training RNN model...")
        rnn_model = RNNLinguisticModel()
        rnn_results = rnn_model.train(training_data, epochs=5)
        print(f"RNN model trained: {rnn_results['status']}")
        
        # Save models
        hmm_model.save_model("models/hmm_model.json")
        word2vec_model.save_model("models/word2vec_model.json")
        rnn_model.save_model("models/rnn_model.json")
        
        print("Models saved to models/ directory")
        
        # Store models for evaluation
        self.models = [hmm_model, word2vec_model, rnn_model]
    
    def _demonstrate_model_evaluation(self):
        """Demonstrate model evaluation capabilities."""
        print("Evaluating linguistic models...")
        
        # Create test data
        test_data = {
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
        
        # Evaluate each model
        evaluation_results = {}
        
        for model in self.models:
            print(f"Evaluating {model.model_name}...")
            
            try:
                # Make predictions
                predictions = model.predict(test_data['sentences'])
                print(f"  Predictions made: {len(predictions)}")
                
                # Evaluate model
                metrics = model.evaluate(test_data)
                print(f"  Evaluation metrics: {metrics}")
                
                evaluation_results[model.model_name] = {
                    'predictions': predictions,
                    'metrics': metrics
                }
                
            except Exception as e:
                print(f"  Error evaluating {model.model_name}: {str(e)}")
                evaluation_results[model.model_name] = {'error': str(e)}
        
        # Save evaluation results
        os.makedirs("results", exist_ok=True)
        def _json_default(o):
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.ndarray,)):
                return o.tolist()
            return str(o)
        with open("results/evaluation_results.json", 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False, default=_json_default)
        
        print("Evaluation results saved to results/evaluation_results.json")
        
        # Store results for analysis
        self.evaluation_results = evaluation_results
    
    def _demonstrate_results_analysis(self):
        """Demonstrate results analysis capabilities."""
        print("Analyzing results...")
        
        # Load evaluation results
        with open("results/evaluation_results.json", 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        print("\nModel Performance Summary:")
        print("-" * 40)
        
        for model_name, model_results in results.items():
            print(f"\n{model_name}:")
            
            if 'error' in model_results:
                print(f"  Error: {model_results['error']}")
                continue
            
            metrics = model_results.get('metrics', {})
            
            if 'overall_accuracy' in metrics:
                print(f"  Overall Accuracy: {metrics['overall_accuracy']:.3f}")
            
            if 'vocabulary_coverage' in metrics:
                print(f"  Vocabulary Coverage: {metrics['vocabulary_coverage']:.3f}")
            
            if 'perplexity' in metrics:
                print(f"  Perplexity: {metrics['perplexity']:.3f}")
            
            if 'semantic_similarity' in metrics:
                print(f"  Semantic Similarity: {metrics['semantic_similarity']:.3f}")
        
        # Create benchmark
        print("\nCreating linguistic benchmark...")
        benchmark = LinguisticBenchmark()
        benchmark.create_standard_benchmark()
        
        # Run benchmark
        benchmark_results = benchmark.run_benchmark(
            self.models,
            benchmark_tasks=['pos_tagging', 'semantic_similarity'],
            benchmark_datasets=['pos_tagging']
        )
        
        print(f"Benchmark completed with {len(benchmark_results['models'])} models")
        
        # Save benchmark results
        os.makedirs("results", exist_ok=True)
        benchmark.save_benchmark_results("results/benchmark_results.json")
        
        print("Benchmark results saved to results/benchmark_results.json")
    
    def demonstrate_individual_components(self):
        """Demonstrate individual components of the framework."""
        print("\n" + "=" * 60)
        print("INDIVIDUAL COMPONENT DEMONSTRATIONS")
        print("=" * 60)
        
        # Data Collection
        print("\n1. DATA COLLECTION COMPONENT")
        print("-" * 40)
        self._demonstrate_data_collection()
        
        # Data Processing
        print("\n2. DATA PROCESSING COMPONENT")
        print("-" * 40)
        self._demonstrate_data_processing()
        
        # Model Training
        print("\n3. MODEL TRAINING COMPONENT")
        print("-" * 40)
        self._demonstrate_model_training()
        
        # Model Evaluation
        print("\n4. MODEL EVALUATION COMPONENT")
        print("-" * 40)
        self._demonstrate_model_evaluation()
        
        # Results Analysis
        print("\n5. RESULTS ANALYSIS COMPONENT")
        print("-" * 40)
        self._demonstrate_results_analysis()
        
        print("\n" + "=" * 60)
        print("INDIVIDUAL COMPONENT DEMONSTRATIONS COMPLETED!")
        print("=" * 60)

def main():
    """Main function to run the basic usage example."""
    example = BasicUsageExample()
    
    print("Linguistic Model Framework - Basic Usage Example")
    print("Choose an option:")
    print("1. Run complete example")
    print("2. Run individual component demonstrations")
    
    choice = input("Enter your choice (1 or 2): ").strip()
    
    if choice == "1":
        example.run_complete_example()
    elif choice == "2":
        example.demonstrate_individual_components()
    else:
        print("Invalid choice. Running complete example...")
        example.run_complete_example()

if __name__ == "__main__":
    main()
