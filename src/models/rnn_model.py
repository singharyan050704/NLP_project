"""
Recurrent Neural Network model for linguistic analysis.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Any, List, Tuple, Optional
import json
from .base_model import BaseLinguisticModel

class LinguisticRNN(nn.Module):
    """
    RNN model for linguistic sequence modeling.
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, 
                 output_dim: int, num_layers: int = 1, rnn_type: str = "LSTM"):
        """
        Initialize the RNN model.
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden state
            output_dim: Dimension of output
            num_layers: Number of RNN layers
            rnn_type: Type of RNN ("LSTM", "GRU", "RNN")
        """
        super(LinguisticRNN, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # RNN layer
        if rnn_type == "LSTM":
            self.rnn = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
        elif rnn_type == "GRU":
            self.rnn = nn.GRU(embedding_dim, hidden_dim, num_layers, batch_first=True)
        else:
            self.rnn = nn.RNN(embedding_dim, hidden_dim, num_layers, batch_first=True)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x, hidden=None):
        """
        Forward pass through the RNN.
        
        Args:
            x: Input tensor
            hidden: Hidden state
            
        Returns:
            Output tensor and hidden state
        """
        # Embedding
        embedded = self.embedding(x)
        
        # RNN
        output, hidden = self.rnn(embedded, hidden)
        
        # Apply dropout
        output = self.dropout(output)
        
        # Output layer
        output = self.fc(output)
        
        return output, hidden
    
    def init_hidden(self, batch_size, device):
        """Initialize hidden state."""
        if self.rnn_type == "LSTM":
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
            return (h0, c0)
        else:
            return torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)

class LinguisticDataset(Dataset):
    """
    Dataset class for linguistic data.
    """
    
    def __init__(self, sequences: List[List[int]], targets: List[List[int]], 
                 max_length: int = 50):
        """
        Initialize the dataset.
        
        Args:
            sequences: Input sequences
            targets: Target sequences
            max_length: Maximum sequence length
        """
        self.sequences = sequences
        self.targets = targets
        self.max_length = max_length
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        target = self.targets[idx]
        
        # Pad sequences
        if len(sequence) < self.max_length:
            sequence = sequence + [0] * (self.max_length - len(sequence))
        else:
            sequence = sequence[:self.max_length]
        
        if len(target) < self.max_length:
            target = target + [0] * (self.max_length - len(target))
        else:
            target = target[:self.max_length]
        
        return torch.tensor(sequence, dtype=torch.long), torch.tensor(target, dtype=torch.long)

class RNNLinguisticModel(BaseLinguisticModel):
    """
    RNN model for linguistic analysis and sequence modeling.
    
    Implements RNN for contextual language understanding in linguistic research.
    """
    
    def __init__(self, language: str = "en", embedding_dim: int = 128, 
                 hidden_dim: int = 256, num_layers: int = 2, rnn_type: str = "LSTM"):
        """
        Initialize the RNN linguistic model.
        
        Args:
            language: Language code for the model
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden state
            num_layers: Number of RNN layers
            rnn_type: Type of RNN ("LSTM", "GRU", "RNN")
        """
        super().__init__("RNN_Linguistic_Model", language)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type
        
        # Model components
        self.model = None
        self.vocab_to_idx = {}
        self.idx_to_vocab = {}
        self.vocabulary = set()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model-specific data
        self._model_specific_data = {}
    
    def train(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Train the RNN model on linguistic data.
        
        Args:
            data: Training data containing sentences
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training results and metrics
        """
        print("Training RNN linguistic model...")
        
        # Extract training sentences
        sentences = data.get('sentences', [])
        if not sentences:
            raise ValueError("Training data must contain 'sentences'")
        
        # Prepare vocabulary
        self._build_vocabulary(sentences)
        
        # Prepare training data
        sequences, targets = self._prepare_sequences(sentences)
        
        # Initialize model
        vocab_size = len(self.vocab_to_idx)
        output_dim = vocab_size  # For language modeling
        
        self.model = LinguisticRNN(
            vocab_size=vocab_size,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            output_dim=output_dim,
            num_layers=self.num_layers,
            rnn_type=self.rnn_type
        ).to(self.device)
        
        # Training parameters
        epochs = kwargs.get('epochs', 10)
        batch_size = kwargs.get('batch_size', 32)
        learning_rate = kwargs.get('learning_rate', 0.001)
        
        # Create dataset and dataloader
        dataset = LinguisticDataset(sequences, targets)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        self.model.train()
        training_losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_sequences, batch_targets in dataloader:
                batch_sequences = batch_sequences.to(self.device)
                batch_targets = batch_targets.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                output, _ = self.model(batch_sequences)
                
                # Reshape for loss calculation
                output = output.view(-1, output_dim)
                batch_targets = batch_targets.view(-1)
                
                # Calculate loss
                loss = criterion(output, batch_targets)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            training_losses.append(avg_loss)
            
            if epoch % 5 == 0:
                print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
        
        # Store training data
        self.training_data = {
            'sentences': sentences,
            'vocabulary_size': len(self.vocabulary),
            'training_sequences': len(sequences)
        }
        
        self.is_trained = True
        
        # Calculate training metrics
        training_metrics = self._calculate_training_metrics(sentences, training_losses)
        self.update_metrics(training_metrics)
        
        print(f"RNN model trained successfully!")
        print(f"Vocabulary size: {len(self.vocabulary)}")
        print(f"Final training loss: {training_losses[-1]:.4f}")
        
        return {
            'status': 'success',
            'vocabulary_size': len(self.vocabulary),
            'final_loss': training_losses[-1],
            'metrics': training_metrics
        }
    
    def predict(self, input_data: Any, **kwargs) -> Any:
        """
        Generate text or predict next words using the RNN model.
        
        Args:
            input_data: Input text for prediction
            **kwargs: Additional prediction parameters
            
        Returns:
            Generated text or predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        
        if isinstance(input_data, str):
            input_text = input_data
        else:
            input_text = str(input_data)
        
        # Tokenize input
        words = input_text.lower().split()
        sequence = [self.vocab_to_idx.get(word, 0) for word in words]
        
        if not sequence:
            return ""
        
        # Convert to tensor
        sequence_tensor = torch.tensor([sequence], dtype=torch.long).to(self.device)
        
        # Generate predictions
        with torch.no_grad():
            output, _ = self.model(sequence_tensor)
            
            # Get predicted word indices
            predicted_indices = torch.argmax(output, dim=-1)
            predicted_words = [self.idx_to_vocab.get(idx.item(), '<UNK>') 
                             for idx in predicted_indices[0]]
        
        return ' '.join(predicted_words)
    
    def evaluate(self, test_data: Dict[str, Any], **kwargs) -> Dict[str, float]:
        """
        Evaluate the RNN model on test data.
        
        Args:
            test_data: Test data for evaluation
            **kwargs: Additional evaluation parameters
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        test_sentences = test_data.get('sentences', [])
        if not test_sentences:
            return {'error': 'No test sentences provided'}
        
        # Calculate perplexity
        perplexity = self._calculate_perplexity(test_sentences)
        
        # Calculate vocabulary coverage
        test_vocab = set()
        for sentence in test_sentences:
            words = sentence.lower().split() if isinstance(sentence, str) else sentence
            test_vocab.update(words)
        
        vocabulary_coverage = len(test_vocab.intersection(self.vocabulary)) / len(test_vocab) if test_vocab else 0
        
        # Calculate sequence accuracy
        sequence_accuracy = self._calculate_sequence_accuracy(test_sentences)
        
        metrics = {
            'perplexity': perplexity,
            'vocabulary_coverage': vocabulary_coverage,
            'sequence_accuracy': sequence_accuracy
        }
        
        self.update_metrics(metrics)
        return metrics
    
    def _build_vocabulary(self, sentences: List):
        """Build vocabulary from sentences."""
        self.vocabulary = set()
        
        for sentence in sentences:
            if isinstance(sentence, str):
                words = sentence.lower().split()
            else:
                words = sentence
            self.vocabulary.update(words)
        
        # Add special tokens
        self.vocabulary.add('<PAD>')
        self.vocabulary.add('<UNK>')
        
        # Create mappings
        self.vocab_to_idx = {word: idx for idx, word in enumerate(sorted(self.vocabulary))}
        self.idx_to_vocab = {idx: word for word, idx in self.vocab_to_idx.items()}
    
    def _prepare_sequences(self, sentences: List) -> Tuple[List[List[int]], List[List[int]]]:
        """Prepare sequences for training."""
        sequences = []
        targets = []
        
        for sentence in sentences:
            if isinstance(sentence, str):
                words = sentence.lower().split()
            else:
                words = sentence
            
            if len(words) < 2:
                continue
            
            # Create input and target sequences
            sequence = [self.vocab_to_idx.get(word, self.vocab_to_idx['<UNK>']) for word in words[:-1]]
            target = [self.vocab_to_idx.get(word, self.vocab_to_idx['<UNK>']) for word in words[1:]]
            
            sequences.append(sequence)
            targets.append(target)
        
        return sequences, targets
    
    def _calculate_perplexity(self, test_sentences: List) -> float:
        """Calculate perplexity on test data."""
        self.model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for sentence in test_sentences:
                if isinstance(sentence, str):
                    words = sentence.lower().split()
                else:
                    words = sentence
                
                if len(words) < 2:
                    continue
                
                sequence = [self.vocab_to_idx.get(word, self.vocab_to_idx['<UNK>']) for word in words[:-1]]
                target = [self.vocab_to_idx.get(word, self.vocab_to_idx['<UNK>']) for word in words[1:]]
                
                if len(sequence) == 0:
                    continue
                
                sequence_tensor = torch.tensor([sequence], dtype=torch.long).to(self.device)
                target_tensor = torch.tensor([target], dtype=torch.long).to(self.device)
                
                output, _ = self.model(sequence_tensor)
                output = output.view(-1, output.size(-1))
                target_tensor = target_tensor.view(-1)
                
                loss = nn.CrossEntropyLoss()(output, target_tensor)
                total_loss += loss.item() * len(target)
                total_tokens += len(target)
        
        if total_tokens == 0:
            return float('inf')
        
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        
        return perplexity
    
    def _calculate_sequence_accuracy(self, test_sentences: List) -> float:
        """Calculate sequence accuracy on test data."""
        self.model.eval()
        correct_sequences = 0
        total_sequences = 0
        
        with torch.no_grad():
            for sentence in test_sentences:
                if isinstance(sentence, str):
                    words = sentence.lower().split()
                else:
                    words = sentence
                
                if len(words) < 2:
                    continue
                
                sequence = [self.vocab_to_idx.get(word, self.vocab_to_idx['<UNK>']) for word in words[:-1]]
                target = [self.vocab_to_idx.get(word, self.vocab_to_idx['<UNK>']) for word in words[1:]]
                
                if len(sequence) == 0:
                    continue
                
                sequence_tensor = torch.tensor([sequence], dtype=torch.long).to(self.device)
                output, _ = self.model(sequence_tensor)
                predicted = torch.argmax(output, dim=-1)
                
                if torch.equal(predicted[0], torch.tensor(target).to(self.device)):
                    correct_sequences += 1
                
                total_sequences += 1
        
        return correct_sequences / total_sequences if total_sequences > 0 else 0.0
    
    def _calculate_training_metrics(self, sentences: List, training_losses: List[float]) -> Dict[str, float]:
        """Calculate training metrics."""
        total_tokens = sum(len(sentence.split() if isinstance(sentence, str) else sentence) for sentence in sentences)
        
        return {
            'training_sentences': len(sentences),
            'training_tokens': total_tokens,
            'vocabulary_size': len(self.vocabulary),
            'final_loss': training_losses[-1] if training_losses else 0.0,
            'min_loss': min(training_losses) if training_losses else 0.0
        }
    
    def _get_model_specific_data(self) -> Dict[str, Any]:
        """Get model-specific data for saving."""
        return {
            'embedding_dim': self.embedding_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'rnn_type': self.rnn_type,
            'vocab_to_idx': self.vocab_to_idx,
            'idx_to_vocab': self.idx_to_vocab,
            'vocabulary': list(self.vocabulary)
        }
    
    def _load_model_specific_data(self, model_data: Dict[str, Any]):
        """Load model-specific data from saved model."""
        self.embedding_dim = model_data.get('embedding_dim', 128)
        self.hidden_dim = model_data.get('hidden_dim', 256)
        self.num_layers = model_data.get('num_layers', 2)
        self.rnn_type = model_data.get('rnn_type', 'LSTM')
        self.vocab_to_idx = model_data.get('vocab_to_idx', {})
        self.idx_to_vocab = model_data.get('idx_to_vocab', {})
        self.vocabulary = set(model_data.get('vocabulary', []))
    
    def _reset_model_specific_data(self):
        """Reset model-specific data."""
        self.model = None
        self.vocab_to_idx = {}
        self.idx_to_vocab = {}
        self.vocabulary = set()
        self._model_specific_data = {}
