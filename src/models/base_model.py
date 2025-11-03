"""
Base class for linguistic models.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np
import json
from pathlib import Path

class BaseLinguisticModel(ABC):
    """
    Abstract base class for linguistic models.
    
    Provides common interface and functionality for all linguistic models
    in the research framework.
    """
    
    def __init__(self, model_name: str, language: str = "en"):
        """
        Initialize the base linguistic model.
        
        Args:
            model_name: Name of the model
            language: Language code for the model
        """
        self.model_name = model_name
        self.language = language
        self.is_trained = False
        self.training_data = None
        self.model_params = {}
        self.metrics = {}
    
    @abstractmethod
    def train(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Train the linguistic model.
        
        Args:
            data: Training data dictionary
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training results and metrics
        """
        pass
    
    @abstractmethod
    def predict(self, input_data: Any, **kwargs) -> Any:
        """
        Make predictions using the trained model.
        
        Args:
            input_data: Input data for prediction
            **kwargs: Additional prediction parameters
            
        Returns:
            Model predictions
        """
        pass
    
    @abstractmethod
    def evaluate(self, test_data: Dict[str, Any], **kwargs) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Args:
            test_data: Test data dictionary
            **kwargs: Additional evaluation parameters
            
        Returns:
            Dictionary containing evaluation metrics
        """
        pass
    
    def save_model(self, file_path: str):
        """
        Save the trained model to file.
        
        Args:
            file_path: Path to save the model
        """
        model_data = {
            'model_name': self.model_name,
            'language': self.language,
            'is_trained': self.is_trained,
            'model_params': self.model_params,
            'metrics': self.metrics,
            'training_data_info': self._get_training_data_info()
        }
        
        # Add model-specific data
        model_data.update(self._get_model_specific_data())
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, indent=2, ensure_ascii=False)
    
    def load_model(self, file_path: str):
        """
        Load a trained model from file.
        
        Args:
            file_path: Path to the saved model
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Model file not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            model_data = json.load(f)
        
        self.model_name = model_data['model_name']
        self.language = model_data['language']
        self.is_trained = model_data['is_trained']
        self.model_params = model_data['model_params']
        self.metrics = model_data['metrics']
        
        # Load model-specific data
        self._load_model_specific_data(model_data)
    
    def _get_training_data_info(self) -> Dict[str, Any]:
        """
        Get information about training data.
        
        Returns:
            Dictionary containing training data information
        """
        if self.training_data is None:
            return {}
        
        return {
            'data_type': type(self.training_data).__name__,
            'data_size': len(self.training_data) if hasattr(self.training_data, '__len__') else 'unknown'
        }
    
    @abstractmethod
    def _get_model_specific_data(self) -> Dict[str, Any]:
        """
        Get model-specific data for saving.
        
        Returns:
            Dictionary containing model-specific data
        """
        pass
    
    @abstractmethod
    def _load_model_specific_data(self, model_data: Dict[str, Any]):
        """
        Load model-specific data from saved model.
        
        Args:
            model_data: Dictionary containing saved model data
        """
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            'model_name': self.model_name,
            'language': self.language,
            'is_trained': self.is_trained,
            'model_params': self.model_params,
            'metrics': self.metrics,
            'training_data_info': self._get_training_data_info()
        }
    
    def update_metrics(self, new_metrics: Dict[str, float]):
        """
        Update model metrics.
        
        Args:
            new_metrics: Dictionary containing new metrics
        """
        self.metrics.update(new_metrics)
    
    def get_metrics(self) -> Dict[str, float]:
        """
        Get current model metrics.
        
        Returns:
            Dictionary containing model metrics
        """
        return self.metrics.copy()
    
    def reset_model(self):
        """
        Reset the model to untrained state.
        """
        self.is_trained = False
        self.training_data = None
        self.metrics = {}
        self._reset_model_specific_data()
    
    @abstractmethod
    def _reset_model_specific_data(self):
        """
        Reset model-specific data.
        """
        pass
