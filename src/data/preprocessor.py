"""
Text preprocessing module for linguistic analysis.
"""

import re
import string
from typing import List, Dict, Any, Optional
import nltk
import os
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tag import pos_tag
import spacy

class TextPreprocessor:
    """
    A comprehensive text preprocessor for linguistic analysis.
    
    Handles cleaning, normalization, tokenization, and feature extraction
    for text data in linguistic research.
    """
    
    def __init__(self, language: str = "en", remove_stopwords: bool = True):
        """
        Initialize the text preprocessor.
        
        Args:
            language: Language code for processing
            remove_stopwords: Whether to remove stopwords
        """
        self.language = language
        self.remove_stopwords_enabled = remove_stopwords
        
        # Initialize NLTK components
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        
        # Download required NLTK data
        self._download_nltk_data()
        
        # Load stopwords with language mapping (NLTK expects 'english', not 'en')
        lang_map = {
            'en': 'english',
            'es': 'spanish',
            'de': 'german',
            'fr': 'french',
            'it': 'italian',
            'pt': 'portuguese',
            'nl': 'dutch',
        }
        sw_lang = lang_map.get(language.lower(), language.lower())
        try:
            self.stopwords = set(stopwords.words(sw_lang))
        except LookupError:
            nltk.download('stopwords')
            self.stopwords = set(stopwords.words(sw_lang))
        
        # Initialize spaCy if available
        self.nlp = None
        try:
            if language == "en":
                self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("spaCy model not available. Using NLTK fallback.")
    
    def _download_nltk_data(self):
        """Download required NLTK data."""
        nltk.data.path.append(os.path.join(os.getcwd(), 'nltk_data'))
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', download_dir='nltk_data')
        
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger')
        
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:]', '', text)
        
        # Remove extra punctuation
        text = re.sub(r'[\.]{2,}', '.', text)
        text = re.sub(r'[\!]{2,}', '!', text)
        text = re.sub(r'[\?]{2,}', '?', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def tokenize(self, text: str, method: str = "word") -> List[str]:
        """
        Tokenize text into words or sentences.
        
        Args:
            text: Input text
            method: Tokenization method ("word" or "sentence")
            
        Returns:
            List of tokens
        """
        if method == "word":
            tokens = word_tokenize(text)
        elif method == "sentence":
            tokens = sent_tokenize(text)
        else:
            raise ValueError("Method must be 'word' or 'sentence'")
        
        return tokens
    
    def remove_stopwords_tokens(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of tokens with stopwords removed
        """
        if not self.remove_stopwords_enabled:
            return tokens
        
        return [token for token in tokens if token not in self.stopwords]
    
    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """
        Apply stemming to tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of stemmed tokens
        """
        return [self.stemmer.stem(token) for token in tokens]
    
    def lemmatize_tokens(self, tokens: List[str], pos_tags: List[str] = None) -> List[str]:
        """
        Apply lemmatization to tokens.
        
        Args:
            tokens: List of tokens
            pos_tags: Optional POS tags for better lemmatization
            
        Returns:
            List of lemmatized tokens
        """
        if pos_tags:
            # Convert POS tags to WordNet format
            pos_mapping = {
                'NN': 'n', 'NNS': 'n', 'NNP': 'n', 'NNPS': 'n',
                'VB': 'v', 'VBD': 'v', 'VBG': 'v', 'VBN': 'v', 'VBP': 'v', 'VBZ': 'v',
                'JJ': 'a', 'JJR': 'a', 'JJS': 'a',
                'RB': 'r', 'RBR': 'r', 'RBS': 'r'
            }
            
            lemmatized = []
            for token, pos in zip(tokens, pos_tags):
                pos_tag = pos_mapping.get(pos, 'n')
                lemmatized.append(self.lemmatizer.lemmatize(token, pos_tag))
            
            return lemmatized
        else:
            return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def extract_features(self, text: str) -> Dict[str, Any]:
        """
        Extract comprehensive linguistic features from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary containing extracted features
        """
        # Basic text statistics
        features = {
            'basic_stats': {
                'char_count': len(text),
                'word_count': len(text.split()),
                'sentence_count': len(sent_tokenize(text)),
                'avg_word_length': sum(len(word) for word in text.split()) / len(text.split()) if text.split() else 0,
                'avg_sentence_length': len(text.split()) / len(sent_tokenize(text)) if sent_tokenize(text) else 0
            }
        }
        
        # Tokenization
        words = word_tokenize(text)
        sentences = sent_tokenize(text)
        
        # POS tagging
        pos_tags = pos_tag(words)
        pos_counts = {}
        for _, tag in pos_tags:
            pos_counts[tag] = pos_counts.get(tag, 0) + 1
        
        features['pos_distribution'] = pos_counts
        
        # Vocabulary analysis
        unique_words = set(words)
        features['vocabulary'] = {
            'vocabulary_size': len(unique_words),
            'type_token_ratio': len(unique_words) / len(words) if words else 0,
            'unique_words': list(unique_words)
        }
        
        # N-gram analysis
        features['ngrams'] = self._extract_ngrams(words, n=2)
        
        # Named entity recognition (if spaCy is available)
        if self.nlp:
            doc = self.nlp(text)
            entities = [(ent.text, ent.label_) for ent in doc.ents]
            entity_counts = {}
            for _, label in entities:
                entity_counts[label] = entity_counts.get(label, 0) + 1
            
            features['entities'] = {
                'entity_list': entities,
                'entity_counts': entity_counts
            }
        
        return features
    
    def _extract_ngrams(self, tokens: List[str], n: int = 2) -> Dict[str, int]:
        """
        Extract n-grams from token list.
        
        Args:
            tokens: List of tokens
            n: N-gram size
            
        Returns:
            Dictionary of n-grams and their counts
        """
        ngrams = {}
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i+n])
            ngrams[ngram] = ngrams.get(ngram, 0) + 1
        
        return ngrams
    
    def preprocess_pipeline(self, text: str, 
                          clean: bool = True,
                          tokenize: bool = True,
                          remove_stopwords: bool = True,
                          lemmatize: bool = False) -> Dict[str, Any]:
        """
        Complete preprocessing pipeline.
        
        Args:
            text: Input text
            clean: Whether to clean the text
            tokenize: Whether to tokenize
            remove_stopwords: Whether to remove stopwords
            lemmatize: Whether to lemmatize
            
        Returns:
            Dictionary containing processed text and features
        """
        result = {'original_text': text}
        
        # Clean text
        if clean:
            text = self.clean_text(text)
            result['cleaned_text'] = text
        
        # Tokenize
        if tokenize:
            words = self.tokenize(text, method="word")
            sentences = self.tokenize(text, method="sentence")
            result['words'] = words
            result['sentences'] = sentences
            
            # Remove stopwords
            if remove_stopwords:
                words = self.remove_stopwords_tokens(words)
                result['words_no_stopwords'] = words
            
            # Lemmatize
            if lemmatize:
                pos_tags = [tag for _, tag in pos_tag(words)]
                lemmatized = self.lemmatize_tokens(words, pos_tags)
                result['lemmatized_words'] = lemmatized
        
        # Extract features
        result['features'] = self.extract_features(text)
        
        return result
    
    def batch_preprocess(self, texts: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts: List of texts to preprocess
            **kwargs: Additional arguments for preprocessing pipeline
            
        Returns:
            List of preprocessing results
        """
        results = []
        for text in texts:
            result = self.preprocess_pipeline(text, **kwargs)
            results.append(result)
        
        return results
