"""
Word2Vec model for linguistic analysis.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from gensim.models import Word2Vec
from gensim.models.keyedvectors import KeyedVectors
import json
from .base_model import BaseLinguisticModel

class Word2VecLinguisticModel(BaseLinguisticModel):
    """
    Word2Vec model for word representation and linguistic analysis.
    
    Implements Word2Vec for word embeddings and semantic analysis
    in linguistic research.
    """
    
    def __init__(self, language: str = "en", vector_size: int = 100, window: int = 5, 
                 min_count: int = 1, workers: int = 4):
        """
        Initialize the Word2Vec linguistic model.
        
        Args:
            language: Language code for the model
            vector_size: Size of word vectors
            window: Maximum distance between current and predicted word
            min_count: Minimum count of words to be included in vocabulary
            workers: Number of worker threads
        """
        super().__init__("Word2Vec_Linguistic_Model", language)
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        
        # Model components
        self.model = None
        self.vocabulary = set()
        self.word_vectors = None
        
        # Model-specific data
        self._model_specific_data = {}
    
    def train(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Train the Word2Vec model on linguistic data.
        
        Args:
            data: Training data containing sentences
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training results and metrics
        """
        print("Training Word2Vec linguistic model...")
        
        # Extract training sentences
        sentences = data.get('sentences', [])
        if not sentences:
            raise ValueError("Training data must contain 'sentences'")
        
        # Prepare sentences for Word2Vec (tokenize if needed)
        tokenized_sentences = []
        for sentence in sentences:
            if isinstance(sentence, str):
                # Simple tokenization - split by whitespace
                tokens = sentence.lower().split()
            else:
                tokens = sentence
            tokenized_sentences.append(tokens)
        
        # Build vocabulary
        self.vocabulary = set()
        for sentence in tokenized_sentences:
            self.vocabulary.update(sentence)
        
        # Train Word2Vec model
        self.model = Word2Vec(
            sentences=tokenized_sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=kwargs.get('sg', 0),  # 0 for CBOW, 1 for Skip-gram
            epochs=kwargs.get('epochs', 5)
        )
        
        # Store word vectors
        self.word_vectors = self.model.wv
        
        # Store training data info
        self.training_data = {
            'sentences': tokenized_sentences,
            'vocabulary_size': len(self.vocabulary),
            'model_vocabulary_size': len(self.model.wv.key_to_index)
        }
        
        self.is_trained = True
        
        # Calculate training metrics
        training_metrics = self._calculate_training_metrics(tokenized_sentences)
        self.update_metrics(training_metrics)
        
        print(f"Word2Vec model trained successfully!")
        print(f"Vocabulary size: {len(self.vocabulary)}")
        print(f"Model vocabulary size: {len(self.model.wv.key_to_index)}")
        
        return {
            'status': 'success',
            'vocabulary_size': len(self.vocabulary),
            'model_vocabulary_size': len(self.model.wv.key_to_index),
            'metrics': training_metrics
        }
    
    def predict(self, input_data: Any, **kwargs) -> Any:
        """
        Get word embeddings and perform similarity analysis.
        
        Args:
            input_data: Input word(s) for analysis
            **kwargs: Additional prediction parameters
            
        Returns:
            Word embeddings or similarity results
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if isinstance(input_data, str):
            words = [input_data]
        else:
            words = input_data
        
        results = {}
        
        for word in words:
            if word in self.model.wv:
                results[word] = {
                    'vector': self.model.wv[word].tolist(),
                    'similar_words': self._get_similar_words(word, topn=kwargs.get('topn', 5))
                }
            else:
                results[word] = {
                    'vector': None,
                    'similar_words': [],
                    'error': 'Word not in vocabulary'
                }
        
        return results
    
    def evaluate(self, test_data: Dict[str, Any], **kwargs) -> Dict[str, float]:
        """
        Evaluate the Word2Vec model on test data.
        
        Args:
            test_data: Test data for evaluation
            **kwargs: Additional evaluation parameters
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Calculate vocabulary coverage
        test_words = set()
        if 'sentences' in test_data:
            for sentence in test_data['sentences']:
                if isinstance(sentence, str):
                    test_words.update(sentence.lower().split())
                else:
                    test_words.update(sentence)
        
        vocabulary_coverage = len(test_words.intersection(self.vocabulary)) / len(test_words) if test_words else 0
        
        # Calculate average similarity between related words
        similarity_score = self._calculate_similarity_score(test_data)
        
        # Calculate semantic coherence
        coherence_score = self._calculate_coherence_score(test_data)
        
        metrics = {
            'vocabulary_coverage': vocabulary_coverage,
            'similarity_score': similarity_score,
            'coherence_score': coherence_score,
            'model_vocabulary_size': len(self.model.wv.key_to_index)
        }
        
        self.update_metrics(metrics)
        return metrics
    
    def get_word_similarity(self, word1: str, word2: str) -> float:
        """
        Calculate similarity between two words.
        
        Args:
            word1: First word
            word2: Second word
            
        Returns:
            Similarity score between -1 and 1
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before calculating similarity")
        
        if word1 not in self.model.wv or word2 not in self.model.wv:
            return 0.0
        
        return self.model.wv.similarity(word1, word2)
    
    def get_most_similar(self, word: str, topn: int = 10) -> List[Tuple[str, float]]:
        """
        Get most similar words to the input word.
        
        Args:
            word: Input word
            topn: Number of similar words to return
            
        Returns:
            List of (word, similarity) tuples
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting similar words")
        
        if word not in self.model.wv:
            return []
        
        return self.model.wv.most_similar(word, topn=topn)
    
    def get_word_analogy(self, word1: str, word2: str, word3: str, topn: int = 5) -> List[Tuple[str, float]]:
        """
        Solve word analogy problems (e.g., king - man + woman = queen).
        
        Args:
            word1: First word in analogy
            word2: Second word in analogy
            word3: Third word in analogy
            topn: Number of results to return
            
        Returns:
            List of (word, similarity) tuples
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before solving analogies")
        
        try:
            return self.model.wv.most_similar(positive=[word2, word3], negative=[word1], topn=topn)
        except KeyError as e:
            print(f"One or more words not in vocabulary: {e}")
            return []
    
    def _get_similar_words(self, word: str, topn: int = 5) -> List[Tuple[str, float]]:
        """Get similar words for a given word."""
        if word not in self.model.wv:
            return []
        
        return self.model.wv.most_similar(word, topn=topn)
    
    def _calculate_training_metrics(self, sentences: List[List[str]]) -> Dict[str, float]:
        """Calculate training metrics."""
        total_tokens = sum(len(sentence) for sentence in sentences)
        unique_words = set()
        for sentence in sentences:
            unique_words.update(sentence)
        
        return {
            'training_sentences': len(sentences),
            'training_tokens': total_tokens,
            'unique_words': len(unique_words),
            'average_sentence_length': total_tokens / len(sentences) if sentences else 0
        }
    
    def _calculate_similarity_score(self, test_data: Dict[str, Any]) -> float:
        """Calculate average similarity score for test data."""
        if 'word_pairs' not in test_data:
            return 0.0
        
        word_pairs = test_data['word_pairs']
        similarities = []
        
        for word1, word2 in word_pairs:
            if word1 in self.model.wv and word2 in self.model.wv:
                similarity = self.model.wv.similarity(word1, word2)
                similarities.append(similarity)
        
        return np.mean(similarities) if similarities else 0.0
    
    def _calculate_coherence_score(self, test_data: Dict[str, Any]) -> float:
        """Calculate semantic coherence score."""
        if 'sentences' not in test_data:
            return 0.0
        
        sentences = test_data['sentences']
        coherence_scores = []
        
        for sentence in sentences:
            if isinstance(sentence, str):
                words = sentence.lower().split()
            else:
                words = sentence
            
            if len(words) < 2:
                continue
            
            # Calculate average pairwise similarity within sentence
            similarities = []
            for i in range(len(words)):
                for j in range(i + 1, len(words)):
                    if words[i] in self.model.wv and words[j] in self.model.wv:
                        similarity = self.model.wv.similarity(words[i], words[j])
                        similarities.append(similarity)
            
            if similarities:
                coherence_scores.append(np.mean(similarities))
        
        return np.mean(coherence_scores) if coherence_scores else 0.0
    
    def _get_model_specific_data(self) -> Dict[str, Any]:
        """Get model-specific data for saving."""
        return {
            'vector_size': self.vector_size,
            'window': self.window,
            'min_count': self.min_count,
            'workers': self.workers,
            'vocabulary': list(self.vocabulary),
            'model_params': {
                'vector_size': self.vector_size,
                'window': self.window,
                'min_count': self.min_count,
                'workers': self.workers
            }
        }
    
    def _load_model_specific_data(self, model_data: Dict[str, Any]):
        """Load model-specific data from saved model."""
        self.vector_size = model_data.get('vector_size', 100)
        self.window = model_data.get('window', 5)
        self.min_count = model_data.get('min_count', 1)
        self.workers = model_data.get('workers', 4)
        self.vocabulary = set(model_data.get('vocabulary', []))
    
    def _reset_model_specific_data(self):
        """Reset model-specific data."""
        self.model = None
        self.vocabulary = set()
        self.word_vectors = None
        self._model_specific_data = {}
