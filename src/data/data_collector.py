"""
Data collection module for gathering text corpora from various sources.
"""

import requests
from bs4 import BeautifulSoup
import os
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import time
from urllib.parse import urljoin, urlparse
import pandas as pd

class DataCollector:
    """
    A data collector for gathering text corpora from various sources.
    
    Supports web scraping, file collection, and API data gathering
    for linguistic research.
    """
    
    def __init__(self, output_dir: str = "data/raw"):
        """
        Initialize the data collector.
        
        Args:
            output_dir: Directory to save collected data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def collect_from_urls(self, urls: List[str], max_pages: int = 10) -> Dict[str, Any]:
        """
        Collect text data from a list of URLs.
        
        Args:
            urls: List of URLs to scrape
            max_pages: Maximum number of pages to process
            
        Returns:
            Dictionary containing collected data and metadata
        """
        collected_data = {
            'sources': [],
            'total_text': '',
            'metadata': {
                'total_urls': len(urls),
                'processed_urls': 0,
                'failed_urls': 0
            }
        }
        
        for i, url in enumerate(urls[:max_pages]):
            try:
                print(f"Processing URL {i+1}/{min(len(urls), max_pages)}: {url}")
                
                response = self.session.get(url, timeout=10)
                response.raise_for_status()
                
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract text content
                text_content = self._extract_text_from_soup(soup)
                
                if text_content.strip():
                    source_data = {
                        'url': url,
                        'text': text_content,
                        'title': soup.title.string if soup.title else '',
                        'timestamp': time.time()
                    }
                    
                    collected_data['sources'].append(source_data)
                    collected_data['total_text'] += text_content + '\n'
                    collected_data['metadata']['processed_urls'] += 1
                
                # Be respectful with requests
                time.sleep(1)
                
            except Exception as e:
                print(f"Error processing {url}: {str(e)}")
                collected_data['metadata']['failed_urls'] += 1
                continue
        
        return collected_data
    
    def _extract_text_from_soup(self, soup: BeautifulSoup) -> str:
        """
        Extract clean text content from BeautifulSoup object.
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            Cleaned text content
        """
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text content
        text = soup.get_text()
        
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def collect_from_files(self, file_paths: List[str]) -> Dict[str, Any]:
        """
        Collect text data from local files.
        
        Args:
            file_paths: List of file paths to process
            
        Returns:
            Dictionary containing collected data
        """
        collected_data = {
            'sources': [],
            'total_text': '',
            'metadata': {
                'total_files': len(file_paths),
                'processed_files': 0,
                'failed_files': 0
            }
        }
        
        for file_path in file_paths:
            try:
                file_path = Path(file_path)
                
                if not file_path.exists():
                    print(f"File not found: {file_path}")
                    collected_data['metadata']['failed_files'] += 1
                    continue
                
                # Read file content
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                if content.strip():
                    source_data = {
                        'file_path': str(file_path),
                        'text': content,
                        'file_size': file_path.stat().st_size,
                        'timestamp': time.time()
                    }
                    
                    collected_data['sources'].append(source_data)
                    collected_data['total_text'] += content + '\n'
                    collected_data['metadata']['processed_files'] += 1
                
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
                collected_data['metadata']['failed_files'] += 1
                continue
        
        return collected_data
    
    def collect_from_api(self, api_url: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Collect data from an API endpoint.
        
        Args:
            api_url: API endpoint URL
            params: Query parameters for the API
            
        Returns:
            Dictionary containing API response data
        """
        try:
            response = self.session.get(api_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            return {
                'api_url': api_url,
                'data': data,
                'status_code': response.status_code,
                'timestamp': time.time()
            }
            
        except Exception as e:
            print(f"Error calling API {api_url}: {str(e)}")
            return {
                'api_url': api_url,
                'error': str(e),
                'timestamp': time.time()
            }
    
    def save_collected_data(self, data: Dict[str, Any], filename: str):
        """
        Save collected data to file.
        
        Args:
            data: Collected data dictionary
            filename: Name of the output file
        """
        output_path = self.output_dir / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Data saved to: {output_path}")
    
    def create_sample_corpus(self, size: str = "small") -> Dict[str, Any]:
        """
        Create a sample corpus for testing purposes.
        
        Args:
            size: Size of the sample corpus ("small", "medium", "large")
            
        Returns:
            Dictionary containing sample corpus data
        """
        sample_texts = {
            "small": [
                "The quick brown fox jumps over the lazy dog.",
                "Natural language processing is a fascinating field of study.",
                "Machine learning algorithms can understand human language patterns.",
                "Linguistic research helps us understand how humans communicate.",
                "Computational models simulate human language behavior."
            ],
            "medium": [
                "The quick brown fox jumps over the lazy dog. This sentence contains every letter of the alphabet.",
                "Natural language processing is a fascinating field of study that combines computer science and linguistics.",
                "Machine learning algorithms can understand human language patterns through statistical analysis.",
                "Linguistic research helps us understand how humans communicate and process information.",
                "Computational models simulate human language behavior using mathematical frameworks.",
                "Text analysis involves tokenization, part-of-speech tagging, and syntactic parsing.",
                "Semantic analysis focuses on understanding the meaning of words and sentences.",
                "Pragmatic analysis considers context and speaker intentions in language use."
            ],
            "large": [
                "The quick brown fox jumps over the lazy dog. This sentence contains every letter of the alphabet and is commonly used for testing.",
                "Natural language processing is a fascinating field of study that combines computer science, linguistics, and artificial intelligence.",
                "Machine learning algorithms can understand human language patterns through statistical analysis and neural networks.",
                "Linguistic research helps us understand how humans communicate and process information in complex ways.",
                "Computational models simulate human language behavior using mathematical frameworks and computational methods.",
                "Text analysis involves tokenization, part-of-speech tagging, syntactic parsing, and semantic analysis.",
                "Semantic analysis focuses on understanding the meaning of words, phrases, and sentences in context.",
                "Pragmatic analysis considers context, speaker intentions, and social factors in language use.",
                "Corpus linguistics studies large collections of text to identify patterns and regularities in language use.",
                "Statistical natural language processing uses probability theory to model language phenomena.",
                "Neural language models learn representations of words and sentences through deep learning techniques.",
                "Transformers have revolutionized natural language processing with their attention mechanisms."
            ]
        }
        
        texts = sample_texts.get(size, sample_texts["small"])
        combined_text = " ".join(texts)
        
        sample_corpus = {
            'text': combined_text,
            'metadata': {
                'size': size,
                'sentence_count': len(texts),
                'word_count': len(combined_text.split()),
                'char_count': len(combined_text),
                'created_at': time.time()
            },
            'sources': [{'text': text, 'index': i} for i, text in enumerate(texts)]
        }
        
        return sample_corpus
