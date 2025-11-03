"""
Linguistic evaluation metrics for model assessment.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from collections import Counter
import math

class LinguisticMetrics:
    """
    Comprehensive linguistic evaluation metrics for model assessment.
    
    Provides various metrics for evaluating linguistic models including
    accuracy, perplexity, semantic similarity, and cognitive similarity.
    """
    
    def __init__(self):
        """Initialize the linguistic metrics calculator."""
        pass
    
    def calculate_accuracy(self, predictions: List, ground_truth: List) -> float:
        """
        Calculate overall accuracy.
        
        Args:
            predictions: List of predicted values
            ground_truth: List of true values
            
        Returns:
            Accuracy score between 0 and 1
        """
        if len(predictions) != len(ground_truth):
            raise ValueError("Predictions and ground truth must have the same length")
        
        correct = sum(1 for pred, truth in zip(predictions, ground_truth) if pred == truth)
        return correct / len(predictions) if predictions else 0.0
    
    def calculate_perplexity(self, probabilities: List[float]) -> float:
        """
        Calculate perplexity from probabilities.
        
        Args:
            probabilities: List of probabilities
            
        Returns:
            Perplexity score
        """
        if not probabilities:
            return float('inf')
        
        # Avoid log(0) by adding small epsilon
        epsilon = 1e-10
        log_probs = [math.log(max(p, epsilon)) for p in probabilities]
        avg_log_prob = np.mean(log_probs)
        perplexity = math.exp(-avg_log_prob)
        
        return perplexity
    
    def calculate_bleu_score(self, predictions: List[str], references: List[List[str]], 
                           n_gram: int = 4) -> float:
        """
        Calculate BLEU score for text generation.
        
        Args:
            predictions: List of predicted sentences
            references: List of reference sentences (can be multiple references)
            n_gram: Maximum n-gram order
            
        Returns:
            BLEU score between 0 and 1
        """
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have the same length")
        
        total_bleu = 0
        
        for pred, refs in zip(predictions, references):
            if not isinstance(refs, list):
                refs = [refs]
            
            # Calculate BLEU for this prediction
            bleu = self._calculate_single_bleu(pred, refs, n_gram)
            total_bleu += bleu
        
        return total_bleu / len(predictions) if predictions else 0.0
    
    def _calculate_single_bleu(self, prediction: str, references: List[str], n_gram: int) -> float:
        """Calculate BLEU score for a single prediction."""
        pred_tokens = prediction.lower().split()
        ref_tokens_list = [ref.lower().split() for ref in references]
        
        # Calculate precision for each n-gram
        precisions = []
        
        for n in range(1, n_gram + 1):
            pred_ngrams = self._get_ngrams(pred_tokens, n)
            ref_ngrams_list = [self._get_ngrams(ref_tokens, n) for ref_tokens in ref_tokens_list]
            
            # Count matches
            matches = 0
            for ngram in pred_ngrams:
                max_count = max(self._count_ngram_in_refs(ngram, ref_ngrams_list))
                matches += min(pred_ngrams[ngram], max_count)
            
            precision = matches / sum(pred_ngrams.values()) if pred_ngrams else 0
            precisions.append(precision)
        
        # Calculate brevity penalty
        pred_length = len(pred_tokens)
        ref_lengths = [len(ref_tokens) for ref_tokens in ref_tokens_list]
        closest_ref_length = min(ref_lengths, key=lambda x: abs(x - pred_length))
        
        brevity_penalty = min(1.0, pred_length / closest_ref_length) if closest_ref_length > 0 else 0
        
        # Calculate BLEU
        if any(p == 0 for p in precisions):
            return 0.0
        
        bleu = brevity_penalty * math.exp(sum(math.log(p) for p in precisions) / len(precisions))
        return bleu
    
    def _get_ngrams(self, tokens: List[str], n: int) -> Dict[Tuple, int]:
        """Get n-grams from token list."""
        ngrams = {}
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i+n])
            ngrams[ngram] = ngrams.get(ngram, 0) + 1
        return ngrams
    
    def _count_ngram_in_refs(self, ngram: Tuple, ref_ngrams_list: List[Dict]) -> List[int]:
        """Count n-gram occurrences in reference lists."""
        counts = []
        for ref_ngrams in ref_ngrams_list:
            counts.append(ref_ngrams.get(ngram, 0))
        return counts
    
    def calculate_rouge_score(self, predictions: List[str], references: List[str], 
                           rouge_type: str = "rouge-1") -> float:
        """
        Calculate ROUGE score for text generation.
        
        Args:
            predictions: List of predicted sentences
            references: List of reference sentences
            rouge_type: Type of ROUGE score ("rouge-1", "rouge-2", "rouge-l")
            
        Returns:
            ROUGE score between 0 and 1
        """
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have the same length")
        
        total_rouge = 0
        
        for pred, ref in zip(predictions, references):
            rouge = self._calculate_single_rouge(pred, ref, rouge_type)
            total_rouge += rouge
        
        return total_rouge / len(predictions) if predictions else 0.0
    
    def _calculate_single_rouge(self, prediction: str, reference: str, rouge_type: str) -> float:
        """Calculate ROUGE score for a single prediction."""
        pred_tokens = prediction.lower().split()
        ref_tokens = reference.lower().split()
        
        if rouge_type == "rouge-1":
            pred_ngrams = self._get_ngrams(pred_tokens, 1)
            ref_ngrams = self._get_ngrams(ref_tokens, 1)
        elif rouge_type == "rouge-2":
            pred_ngrams = self._get_ngrams(pred_tokens, 2)
            ref_ngrams = self._get_ngrams(ref_tokens, 2)
        elif rouge_type == "rouge-l":
            return self._calculate_rouge_l(pred_tokens, ref_tokens)
        else:
            raise ValueError(f"Unsupported ROUGE type: {rouge_type}")
        
        # Calculate overlap
        overlap = 0
        for ngram in pred_ngrams:
            overlap += min(pred_ngrams[ngram], ref_ngrams.get(ngram, 0))
        
        # Calculate precision and recall
        precision = overlap / sum(pred_ngrams.values()) if pred_ngrams else 0
        recall = overlap / sum(ref_ngrams.values()) if ref_ngrams else 0
        
        # Calculate F1 score
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    
    def _calculate_rouge_l(self, pred_tokens: List[str], ref_tokens: List[str]) -> float:
        """Calculate ROUGE-L score using longest common subsequence."""
        # Calculate LCS length
        lcs_length = self._lcs_length(pred_tokens, ref_tokens)
        
        # Calculate precision and recall
        precision = lcs_length / len(pred_tokens) if pred_tokens else 0
        recall = lcs_length / len(ref_tokens) if ref_tokens else 0
        
        # Calculate F1 score
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    
    def _lcs_length(self, seq1: List[str], seq2: List[str]) -> int:
        """Calculate length of longest common subsequence."""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    def calculate_semantic_similarity(self, embeddings1: np.ndarray, embeddings2: np.ndarray) -> float:
        """
        Calculate semantic similarity between embeddings.
        
        Args:
            embeddings1: First set of embeddings
            embeddings2: Second set of embeddings
            
        Returns:
            Average cosine similarity
        """
        if embeddings1.shape != embeddings2.shape:
            raise ValueError("Embeddings must have the same shape")
        
        similarities = []
        for i in range(len(embeddings1)):
            # Calculate cosine similarity
            dot_product = np.dot(embeddings1[i], embeddings2[i])
            norm1 = np.linalg.norm(embeddings1[i])
            norm2 = np.linalg.norm(embeddings2[i])
            
            if norm1 == 0 or norm2 == 0:
                similarity = 0.0
            else:
                similarity = dot_product / (norm1 * norm2)
            
            similarities.append(similarity)
        
        return np.mean(similarities)
    
    def calculate_cognitive_similarity(self, model_predictions: List, human_predictions: List) -> float:
        """
        Calculate cognitive similarity between model and human predictions.
        
        Args:
            model_predictions: Model predictions
            human_predictions: Human predictions
            
        Returns:
            Cognitive similarity score
        """
        if len(model_predictions) != len(human_predictions):
            raise ValueError("Model and human predictions must have the same length")
        
        # Calculate correlation
        correlation = np.corrcoef(model_predictions, human_predictions)[0, 1]
        
        # Handle NaN correlation
        if np.isnan(correlation):
            correlation = 0.0
        
        return correlation
    
    def calculate_interpretability_score(self, model_outputs: List[Dict], 
                                      human_explanations: List[str]) -> float:
        """
        Calculate interpretability score for model outputs.
        
        Args:
            model_outputs: Model outputs with explanations
            human_explanations: Human explanations
            
        Returns:
            Interpretability score
        """
        if len(model_outputs) != len(human_explanations):
            raise ValueError("Model outputs and human explanations must have the same length")
        
        # Simple interpretability score based on explanation length and clarity
        scores = []
        
        for model_output, human_explanation in zip(model_outputs, human_explanations):
            # Extract model explanation
            model_explanation = model_output.get('explanation', '')
            
            # Calculate similarity between explanations
            similarity = self._calculate_text_similarity(model_explanation, human_explanation)
            scores.append(similarity)
        
        return np.mean(scores) if scores else 0.0
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts."""
        # Simple word overlap similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def calculate_comprehensive_metrics(self, predictions: List, ground_truth: List, 
                                      **kwargs) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            predictions: Model predictions
            ground_truth: Ground truth values
            **kwargs: Additional parameters for specific metrics
            
        Returns:
            Dictionary containing all metrics
        """
        metrics = {}
        
        # Basic accuracy
        metrics['accuracy'] = self.calculate_accuracy(predictions, ground_truth)
        
        # BLEU score (if applicable)
        if 'references' in kwargs:
            metrics['bleu_score'] = self.calculate_bleu_score(predictions, kwargs['references'])
        
        # ROUGE score (if applicable)
        if 'rouge_references' in kwargs:
            metrics['rouge_score'] = self.calculate_rouge_score(predictions, kwargs['rouge_references'])
        
        # Semantic similarity (if embeddings provided)
        if 'embeddings1' in kwargs and 'embeddings2' in kwargs:
            metrics['semantic_similarity'] = self.calculate_semantic_similarity(
                kwargs['embeddings1'], kwargs['embeddings2']
            )
        
        # Cognitive similarity (if human predictions provided)
        if 'human_predictions' in kwargs:
            metrics['cognitive_similarity'] = self.calculate_cognitive_similarity(
                predictions, kwargs['human_predictions']
            )
        
        return metrics
