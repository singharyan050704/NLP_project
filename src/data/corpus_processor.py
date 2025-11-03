"""
Corpus processing module for handling text corpora and linguistic data.
"""

import os
import json
import pandas as pd
from typing import List, Dict, Any, Optional
from pathlib import Path
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk
from nltk.parse import DependencyGraph
import spacy

class CorpusProcessor:
    """
    A comprehensive corpus processor for linguistic analysis.
    
    Handles text corpora processing, tokenization, POS tagging,
    and dependency parsing for linguistic research.
    """
    
    def __init__(self, language: str = "en"):
        """
        Initialize the corpus processor.
        
        Args:
            language: Language code for processing (default: "en")
        """
        self.language = language
        self.nlp = None
        self._setup_nltk()
        self._setup_spacy()
    
    def _setup_nltk(self):
        """Download required NLTK data."""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger')
        
        try:
            nltk.data.find('chunkers/maxent_ne_chunker')
        except LookupError:
            nltk.download('maxent_ne_chunker')
        
        try:
            nltk.data.find('corpora/words')
        except LookupError:
            nltk.download('words')
    
    def _setup_spacy(self):
        """Initialize spaCy model."""
        try:
            if self.language == "en":
                self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("spaCy model not found. Please install with: python -m spacy download en_core_web_sm")
    
    def load_corpus(self, file_path: str) -> Dict[str, Any]:
        """
        Load corpus from various file formats.
        
        Args:
            file_path: Path to the corpus file
            
        Returns:
            Dictionary containing corpus data and metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {file_path}")
        
        corpus_data = {
            'file_path': str(file_path),
            'language': self.language,
            'text': '',
            'sentences': [],
            'tokens': [],
            'metadata': {}
        }
        
        # Load text based on file extension
        if file_path.suffix.lower() == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                corpus_data['text'] = f.read()
        
        elif file_path.suffix.lower() == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                corpus_data['text'] = data.get('text', '')
                corpus_data['metadata'] = data.get('metadata', {})
        
        elif file_path.suffix.lower() == '.csv':
            df = pd.read_csv(file_path)
            corpus_data['text'] = ' '.join(df['text'].astype(str))
            corpus_data['metadata'] = {'rows': len(df)}
        
        else:
            # Try to read as plain text
            with open(file_path, 'r', encoding='utf-8') as f:
                corpus_data['text'] = f.read()
        
        # Process the loaded text
        corpus_data = self._process_text(corpus_data)
        
        return corpus_data
    
    def _process_text(self, corpus_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process the loaded text for linguistic analysis.
        
        Args:
            corpus_data: Dictionary containing corpus data
            
        Returns:
            Updated corpus data with processed linguistic features
        """
        text = corpus_data['text']
        
        # Basic text statistics
        corpus_data['metadata'].update({
            'char_count': len(text),
            'word_count': len(text.split()),
            'sentence_count': len(sent_tokenize(text))
        })
        
        # Tokenization
        corpus_data['sentences'] = sent_tokenize(text)
        corpus_data['tokens'] = word_tokenize(text)
        
        # POS tagging
        corpus_data['pos_tags'] = pos_tag(corpus_data['tokens'])
        
        # Named entity recognition
        if self.nlp:
            doc = self.nlp(text)
            corpus_data['entities'] = [(ent.text, ent.label_) for ent in doc.ents]
            corpus_data['dependencies'] = [(token.text, token.dep_, token.head.text) 
                                        for token in doc]
        else:
            # Fallback to NLTK: convert ne_chunk tree to list of (text, label)
            chunks = ne_chunk(corpus_data['pos_tags'])
            entities = []
            for chunk in chunks:
                if hasattr(chunk, 'label'):
                    ent_text = ' '.join(tok for tok, _ in chunk.leaves())
                    entities.append((ent_text, chunk.label()))
            corpus_data['entities'] = entities
            corpus_data['dependencies'] = []
        
        return corpus_data
    
    def extract_linguistic_features(self, corpus_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract comprehensive linguistic features from corpus.
        
        Args:
            corpus_data: Processed corpus data
            
        Returns:
            Dictionary containing extracted linguistic features
        """
        features = {
            'vocabulary': {},
            'syntax': {},
            'semantics': {},
            'morphology': {}
        }
        
        # Vocabulary features
        tokens = corpus_data['tokens']
        unique_tokens = set(tokens)
        features['vocabulary'] = {
            'vocabulary_size': len(unique_tokens),
            'type_token_ratio': len(unique_tokens) / len(tokens) if tokens else 0,
            'average_word_length': sum(len(token) for token in tokens) / len(tokens) if tokens else 0
        }
        
        # Syntax features
        pos_tags = [tag for _, tag in corpus_data['pos_tags']]
        pos_counts = {}
        for tag in pos_tags:
            pos_counts[tag] = pos_counts.get(tag, 0) + 1
        
        features['syntax'] = {
            'pos_distribution': pos_counts,
            'average_sentence_length': len(tokens) / len(corpus_data['sentences']) if corpus_data['sentences'] else 0
        }
        
        # Semantic features
        if corpus_data.get('entities'):
            entity_types = {}
            for _, label in corpus_data['entities']:
                entity_types[label] = entity_types.get(label, 0) + 1
            
            features['semantics'] = {
                'entity_distribution': entity_types,
                'entity_count': len(corpus_data['entities'])
            }
        
        return features
    
    def save_processed_corpus(self, corpus_data: Dict[str, Any], output_path: str):
        """
        Save processed corpus data to file.
        
        Args:
            corpus_data: Processed corpus data
            output_path: Path to save the processed data
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(corpus_data, f, indent=2, ensure_ascii=False)
    
    def get_corpus_statistics(self, corpus_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive statistics for the corpus.
        
        Args:
            corpus_data: Processed corpus data
            
        Returns:
            Dictionary containing corpus statistics
        """
        stats = {
            'basic_stats': corpus_data['metadata'],
            'linguistic_features': self.extract_linguistic_features(corpus_data)
        }
        
        return stats
