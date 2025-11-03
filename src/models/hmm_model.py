"""
Hidden Markov Model for linguistic analysis.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict, Counter
import json
from .base_model import BaseLinguisticModel

class HMMLinguisticModel(BaseLinguisticModel):
    """
    Hidden Markov Model for linguistic sequence prediction and POS tagging.
    
    Implements HMM for syntax and POS tagging tasks in linguistic research.
    """
    
    def __init__(self, language: str = "en", smoothing: float = 0.1):
        """
        Initialize the HMM linguistic model.
        
        Args:
            language: Language code for the model
            smoothing: Smoothing parameter for probability estimation
        """
        super().__init__("HMM_Linguistic_Model", language)
        self.smoothing = smoothing
        
        # Model parameters
        self.transition_probs = {}  # P(tag_i | tag_i-1)
        self.emission_probs = {}    # P(word | tag)
        self.initial_probs = {}     # P(tag_0)
        
        # Vocabulary and tag sets
        self.vocabulary = set()
        self.tag_set = set()
        
        # Model-specific data
        self._model_specific_data = {}
    
    def train(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Train the HMM model on linguistic data.
        
        Args:
            data: Training data containing sentences and POS tags
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training results and metrics
        """
        print("Training HMM linguistic model...")
        
        # Extract training sentences and tags
        sentences = data.get('sentences', [])
        pos_tags = data.get('pos_tags', [])
        
        if not sentences or not pos_tags:
            raise ValueError("Training data must contain 'sentences' and 'pos_tags'")
        
        # Build vocabulary and tag set
        self.vocabulary = set()
        self.tag_set = set()
        
        for sentence, tags in zip(sentences, pos_tags):
            words = sentence.split() if isinstance(sentence, str) else sentence
            self.vocabulary.update(words)
            self.tag_set.update(tags)
        
        # Initialize probability tables
        self._initialize_probabilities()
        
        # Count transitions and emissions
        transition_counts = defaultdict(lambda: defaultdict(int))
        emission_counts = defaultdict(lambda: defaultdict(int))
        initial_counts = defaultdict(int)
        
        for sentence, tags in zip(sentences, pos_tags):
            words = sentence.split() if isinstance(sentence, str) else sentence
            
            if len(words) != len(tags):
                continue
            
            # Count initial probabilities
            if tags:
                initial_counts[tags[0]] += 1
            
            # Count transitions and emissions
            for i in range(len(words)):
                word = words[i]
                tag = tags[i]
                
                # Emission probability
                emission_counts[tag][word] += 1
                
                # Transition probability
                if i > 0:
                    prev_tag = tags[i-1]
                    transition_counts[prev_tag][tag] += 1
        
        # Calculate probabilities with smoothing
        self._calculate_probabilities(transition_counts, emission_counts, initial_counts)
        
        # Store training data
        self.training_data = {
            'sentences': sentences,
            'pos_tags': pos_tags,
            'vocabulary_size': len(self.vocabulary),
            'tag_set_size': len(self.tag_set)
        }
        
        self.is_trained = True
        
        # Calculate training metrics
        training_metrics = self._calculate_training_metrics(sentences, pos_tags)
        self.update_metrics(training_metrics)
        
        print(f"HMM model trained successfully!")
        print(f"Vocabulary size: {len(self.vocabulary)}")
        print(f"Tag set size: {len(self.tag_set)}")
        
        return {
            'status': 'success',
            'vocabulary_size': len(self.vocabulary),
            'tag_set_size': len(self.tag_set),
            'metrics': training_metrics
        }
    
    def predict(self, input_data: Any, **kwargs) -> Any:
        """
        Predict POS tags for input sentences using Viterbi algorithm.
        
        Args:
            input_data: Input sentence(s) for prediction
            **kwargs: Additional prediction parameters
            
        Returns:
            Predicted POS tags
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if isinstance(input_data, str):
            sentences = [input_data]
        else:
            sentences = input_data
        
        predictions = []
        
        for sentence in sentences:
            words = sentence.split() if isinstance(sentence, str) else sentence
            predicted_tags = self._viterbi_algorithm(words)
            predictions.append(predicted_tags)
        
        return predictions[0] if len(predictions) == 1 else predictions
    
    def evaluate(self, test_data: Dict[str, Any], **kwargs) -> Dict[str, float]:
        """
        Evaluate the HMM model on test data.
        
        Args:
            test_data: Test data containing sentences and true POS tags
            **kwargs: Additional evaluation parameters
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        test_sentences = test_data.get('sentences', [])
        true_tags = test_data.get('pos_tags', [])
        
        if not test_sentences or not true_tags:
            raise ValueError("Test data must contain 'sentences' and 'pos_tags'")
        
        # Make predictions
        predicted_tags = self.predict(test_sentences)
        
        # Calculate accuracy metrics
        total_tokens = 0
        correct_tokens = 0
        
        for true_tag_sequence, pred_tag_sequence in zip(true_tags, predicted_tags):
            for true_tag, pred_tag in zip(true_tag_sequence, pred_tag_sequence):
                total_tokens += 1
                if true_tag == pred_tag:
                    correct_tokens += 1
        
        accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0.0
        
        # Calculate per-tag accuracy
        tag_accuracy = self._calculate_per_tag_accuracy(true_tags, predicted_tags)
        
        metrics = {
            'overall_accuracy': accuracy,
            'total_tokens': total_tokens,
            'correct_tokens': correct_tokens,
            'per_tag_accuracy': tag_accuracy
        }
        
        self.update_metrics(metrics)
        return metrics
    
    def _initialize_probabilities(self):
        """Initialize probability tables with zeros."""
        self.transition_probs = defaultdict(lambda: defaultdict(float))
        self.emission_probs = defaultdict(lambda: defaultdict(float))
        self.initial_probs = defaultdict(float)
    
    def _calculate_probabilities(self, transition_counts, emission_counts, initial_counts):
        """Calculate probabilities with smoothing."""
        total_initial = sum(initial_counts.values())
        
        # Initial probabilities
        for tag in self.tag_set:
            count = initial_counts[tag] + self.smoothing
            self.initial_probs[tag] = count / (total_initial + self.smoothing * len(self.tag_set))
        
        # Transition probabilities
        for prev_tag in self.tag_set:
            total_transitions = sum(transition_counts[prev_tag].values())
            for next_tag in self.tag_set:
                count = transition_counts[prev_tag][next_tag] + self.smoothing
                self.transition_probs[prev_tag][next_tag] = count / (total_transitions + self.smoothing * len(self.tag_set))
        
        # Emission probabilities
        for tag in self.tag_set:
            total_emissions = sum(emission_counts[tag].values())
            for word in self.vocabulary:
                count = emission_counts[tag][word] + self.smoothing
                self.emission_probs[tag][word] = count / (total_emissions + self.smoothing * len(self.vocabulary))
    
    def _viterbi_algorithm(self, words: List[str]) -> List[str]:
        """
        Implement Viterbi algorithm for POS tagging.
        
        Args:
            words: List of words to tag
            
        Returns:
            List of predicted POS tags
        """
        if not words:
            return []
        
        n = len(words)
        m = len(self.tag_set)
        tag_list = list(self.tag_set)
        
        # Initialize Viterbi table
        viterbi = np.zeros((n, m))
        backpointer = np.zeros((n, m), dtype=int)
        
        # Initialization
        for j, tag in enumerate(tag_list):
            initial_prob = self.initial_probs[tag]
            emission_prob = self.emission_probs[tag][words[0]]
            viterbi[0][j] = initial_prob * emission_prob
        
        # Recursion
        for t in range(1, n):
            for j, tag in enumerate(tag_list):
                max_prob = 0
                max_index = 0
                
                for k, prev_tag in enumerate(tag_list):
                    prob = viterbi[t-1][k] * self.transition_probs[prev_tag][tag] * self.emission_probs[tag][words[t]]
                    if prob > max_prob:
                        max_prob = prob
                        max_index = k
                
                viterbi[t][j] = max_prob
                backpointer[t][j] = max_index
        
        # Termination
        max_final_prob = 0
        max_final_index = 0
        for j in range(m):
            if viterbi[n-1][j] > max_final_prob:
                max_final_prob = viterbi[n-1][j]
                max_final_index = j
        
        # Backtracking
        predicted_tags = []
        current_index = max_final_index
        
        for t in range(n-1, -1, -1):
            predicted_tags.append(tag_list[current_index])
            current_index = backpointer[t][current_index]
        
        return predicted_tags[::-1]
    
    def _calculate_training_metrics(self, sentences: List, pos_tags: List) -> Dict[str, float]:
        """Calculate training metrics."""
        total_tokens = sum(len(tags) for tags in pos_tags)
        unique_words = set()
        for sentence in sentences:
            words = sentence.split() if isinstance(sentence, str) else sentence
            unique_words.update(words)
        
        return {
            'training_sentences': len(sentences),
            'training_tokens': total_tokens,
            'unique_words': len(unique_words),
            'vocabulary_coverage': len(unique_words) / len(self.vocabulary) if self.vocabulary else 0
        }
    
    def _calculate_per_tag_accuracy(self, true_tags: List, predicted_tags: List) -> Dict[str, float]:
        """Calculate accuracy for each POS tag."""
        tag_counts = defaultdict(int)
        tag_correct = defaultdict(int)
        
        for true_sequence, pred_sequence in zip(true_tags, predicted_tags):
            for true_tag, pred_tag in zip(true_sequence, pred_sequence):
                tag_counts[true_tag] += 1
                if true_tag == pred_tag:
                    tag_correct[true_tag] += 1
        
        tag_accuracy = {}
        for tag in tag_counts:
            tag_accuracy[tag] = tag_correct[tag] / tag_counts[tag]
        
        return tag_accuracy
    
    def _get_model_specific_data(self) -> Dict[str, Any]:
        """Get model-specific data for saving."""
        return {
            'transition_probs': dict(self.transition_probs),
            'emission_probs': dict(self.emission_probs),
            'initial_probs': dict(self.initial_probs),
            'vocabulary': list(self.vocabulary),
            'tag_set': list(self.tag_set),
            'smoothing': self.smoothing
        }
    
    def _load_model_specific_data(self, model_data: Dict[str, Any]):
        """Load model-specific data from saved model."""
        self.transition_probs = defaultdict(lambda: defaultdict(float), model_data.get('transition_probs', {}))
        self.emission_probs = defaultdict(lambda: defaultdict(float), model_data.get('emission_probs', {}))
        self.initial_probs = defaultdict(float, model_data.get('initial_probs', {}))
        self.vocabulary = set(model_data.get('vocabulary', []))
        self.tag_set = set(model_data.get('tag_set', []))
        self.smoothing = model_data.get('smoothing', 0.1)
    
    def _reset_model_specific_data(self):
        """Reset model-specific data."""
        self.transition_probs = {}
        self.emission_probs = {}
        self.initial_probs = {}
        self.vocabulary = set()
        self.tag_set = set()
        self._model_specific_data = {}
