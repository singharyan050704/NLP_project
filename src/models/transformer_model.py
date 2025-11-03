"""
Transformer model for linguistic analysis.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForMaskedLM, GPT2Tokenizer, GPT2LMHeadModel
from typing import Dict, Any, List, Tuple, Optional
import json
import numpy as np
from .base_model import BaseLinguisticModel

class TransformerLinguisticModel(BaseLinguisticModel):
    """
    Transformer model for linguistic analysis using BERT and GPT.
    
    Implements transformer models for deep contextual embeddings
    and linguistic meaning analysis.
    """
    
    def __init__(self, language: str = "en", model_type: str = "bert", 
                 model_name: str = "prajjwal1/bert-tiny"):
        """
        Initialize the Transformer linguistic model.
        
        Args:
            language: Language code for the model
            model_type: Type of transformer model ("bert", "gpt2")
            model_name: Name of the pre-trained model
        """
        super().__init__("Transformer_Linguistic_Model", language)
        self.model_type = model_type
        self.model_name = model_name
        
        # Model components
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model-specific data
        self._model_specific_data = {}
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the transformer model and tokenizer with robust handling."""
        import os
        offline_env = os.environ.get('HF_HUB_OFFLINE') or os.environ.get('TRANSFORMERS_OFFLINE')
        offline = str(offline_env).lower() in ("1", "true", "yes")
        
        def _load(local_files_only: bool = False):
            if self.model_type == "bert":
                tok = BertTokenizer.from_pretrained(self.model_name, local_files_only=local_files_only)
                mdl = BertForMaskedLM.from_pretrained(self.model_name, local_files_only=local_files_only)
            elif self.model_type == "gpt2":
                tok = GPT2Tokenizer.from_pretrained(self.model_name, local_files_only=local_files_only)
                mdl = GPT2LMHeadModel.from_pretrained(self.model_name, local_files_only=local_files_only)
            else:
                raise ValueError(f"Unsupported model type: {self.model_type}")
            return tok, mdl
        
        try:
            # Try normal online load first (unless forced offline)
            if not offline:
                self.tokenizer, self.model = _load(local_files_only=False)
            else:
                self.tokenizer, self.model = _load(local_files_only=True)
            self.model.to(self.device)
            print(f"Initialized {self.model_type} model: {self.model_name}")
        except Exception as e1:
            # Fallback: try local_files_only if online failed
            try:
                self.tokenizer, self.model = _load(local_files_only=True)
                self.model.to(self.device)
                print(f"Initialized {self.model_type} model from local cache: {self.model_name}")
            except Exception as e2:
                msg = (
                    f"Transformer init failed for '{self.model_name}' ({self.model_type}). "
                    f"Ensure internet access to download or set HF_HUB_OFFLINE with cached files. "
                    f"Primary error: {str(e1)} | Fallback error: {str(e2)}"
                )
                raise RuntimeError(msg)
    
    def train(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Fine-tune the transformer model on linguistic data.
        
        Args:
            data: Training data containing sentences
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary containing training results and metrics
        """
        print(f"Fine-tuning {self.model_type} linguistic model...")
        
        # Extract training sentences
        sentences = data.get('sentences', [])
        if not sentences:
            raise ValueError("Training data must contain 'sentences'")
        
        # Training parameters
        epochs = kwargs.get('epochs', 3)
        batch_size = kwargs.get('batch_size', 8)
        learning_rate = kwargs.get('learning_rate', 2e-5)
        
        # Set model to training mode
        self.model.train()
        
        # Setup optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        training_losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0
            num_batches = 0
            
            # Process sentences in batches
            for i in range(0, len(sentences), batch_size):
                batch_sentences = sentences[i:i+batch_size]
                
                # Tokenize batch
                if self.model_type == "bert":
                    batch_loss = self._train_bert_batch(batch_sentences, optimizer)
                elif self.model_type == "gpt2":
                    batch_loss = self._train_gpt2_batch(batch_sentences, optimizer)
                
                epoch_loss += batch_loss
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0
            training_losses.append(avg_loss)
            
            print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
        
        # Store training data
        self.training_data = {
            'sentences': sentences,
            'model_type': self.model_type,
            'model_name': self.model_name
        }
        
        self.is_trained = True
        
        # Calculate training metrics
        training_metrics = self._calculate_training_metrics(sentences, training_losses)
        self.update_metrics(training_metrics)
        
        print(f"Transformer model fine-tuned successfully!")
        print(f"Final training loss: {training_losses[-1]:.4f}")
        
        return {
            'status': 'success',
            'model_type': self.model_type,
            'final_loss': training_losses[-1],
            'metrics': training_metrics
        }
    
    def _train_bert_batch(self, batch_sentences: List[str], optimizer) -> float:
        """Train BERT (Masked LM head) on a batch of sentences."""
        # Tokenize sentences
        inputs = self.tokenizer(
            batch_sentences,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)

        # Use labels for MLM loss (simple: predict tokens themselves)
        labels = inputs["input_ids"].clone()
        outputs = self.model(**inputs, labels=labels)
        loss = outputs.loss if hasattr(outputs, 'loss') else None

        optimizer.zero_grad()
        if loss is not None and getattr(loss, 'requires_grad', False):
            loss.backward()
            optimizer.step()
            return float(loss.item())
        else:
            # No grad path; skip update to avoid runtime error
            return 0.0
    
    def _train_gpt2_batch(self, batch_sentences: List[str], optimizer) -> float:
        """Train GPT-2 on a batch of sentences."""
        # Tokenize sentences
        inputs = self.tokenizer(
            batch_sentences,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        # Forward pass
        outputs = self.model(**inputs, labels=inputs["input_ids"])
        
        # Calculate loss
        loss = outputs.loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        return loss.item()
    
    def predict(self, input_data: Any, **kwargs) -> Any:
        """
        Generate embeddings or text using the transformer model.
        
        Args:
            input_data: Input text for prediction
            **kwargs: Additional prediction parameters
            
        Returns:
            Embeddings or generated text
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        
        if isinstance(input_data, str):
            sentences = [input_data]
        else:
            sentences = input_data
        
        results = []
        
        with torch.no_grad():
            for sentence in sentences:
                if self.model_type == "bert":
                    result = self._get_bert_embeddings(sentence)
                elif self.model_type == "gpt2":
                    result = self._generate_gpt2_text(sentence, **kwargs)
                
                results.append(result)
        
        return results[0] if len(results) == 1 else results
    
    def _get_bert_embeddings(self, sentence: str) -> Dict[str, Any]:
        """Get BERT embeddings for a sentence, compatible with BertForMaskedLM."""
        inputs = self.tokenizer(
            sentence,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256
        ).to(self.device)

        token_embeddings = None
        pooled = None

        try:
            # If using BertForMaskedLM, access base model for hidden states
            if hasattr(self.model, 'bert'):
                base_outputs = self.model.bert(**{k: v for k, v in inputs.items() if k in ['input_ids','token_type_ids','attention_mask']})
                token_embeddings = base_outputs.last_hidden_state  # [1, seq, hidden]
                # Pool by mean if pooler not available
                pooled = token_embeddings.mean(dim=1)
            else:
                outputs = self.model(**inputs, output_hidden_states=True)
                # Use last hidden state if available; else average logits
                if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
                    token_embeddings = outputs.last_hidden_state
                    pooled = token_embeddings.mean(dim=1)
                elif hasattr(outputs, 'logits') and outputs.logits is not None:
                    pooled = outputs.logits.mean(dim=1)
        except Exception:
            pass

        if token_embeddings is None:
            # Fallback: simple embedding from input ids (zeros) to avoid crashes
            token_embeddings = torch.zeros((1, inputs['input_ids'].shape[1], 16), device=self.device)
        if pooled is None:
            pooled = token_embeddings.mean(dim=1)

        return {
            'sentence': sentence,
            'token_embeddings': token_embeddings.detach().cpu().numpy(),
            'pooled_embeddings': pooled.detach().cpu().numpy(),
            'tokens': self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        }
    
    def _generate_gpt2_text(self, prompt: str, max_length: int = 50, 
                           temperature: float = 0.7) -> Dict[str, Any]:
        """Generate text using GPT-2."""
        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate text
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode generated text
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return {
            'prompt': prompt,
            'generated_text': generated_text,
            'max_length': max_length,
            'temperature': temperature
        }
    
    def evaluate(self, test_data: Dict[str, Any], **kwargs) -> Dict[str, float]:
        """
        Evaluate the transformer model on test data.
        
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
        
        # Calculate semantic similarity
        similarity_score = self._calculate_semantic_similarity(test_sentences)
        
        # Calculate embedding quality
        embedding_quality = self._calculate_embedding_quality(test_sentences)
        
        metrics = {
            'perplexity': perplexity,
            'semantic_similarity': similarity_score,
            'embedding_quality': embedding_quality
        }
        
        self.update_metrics(metrics)
        return metrics
    
    def _calculate_perplexity(self, test_sentences: List[str]) -> float:
        """Calculate perplexity on test data.
        For BERT MLM, compute loss with labels to ensure a valid loss; for GPT-2, standard LM loss.
        """
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for sentence in test_sentences:
                inputs = self.tokenizer(
                    sentence,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256
                ).to(self.device)

                if inputs["input_ids"].numel() == 0:
                    continue

                if self.model_type == "bert":
                    labels = inputs["input_ids"].clone()
                    outputs = self.model(**inputs, labels=labels)
                    loss = outputs.loss if hasattr(outputs, 'loss') and outputs.loss is not None else None
                else:  # gpt2
                    outputs = self.model(**inputs, labels=inputs["input_ids"])
                    loss = outputs.loss

                if loss is not None:
                    total_loss += float(loss.item()) * inputs["input_ids"].size(1)
                    total_tokens += inputs["input_ids"].size(1)

        if total_tokens == 0:
            return float('inf')

        avg_loss = total_loss / total_tokens
        return float(np.exp(avg_loss))
    
    def _calculate_semantic_similarity(self, test_sentences: List[str]) -> float:
        """Calculate semantic similarity score using pooled embeddings."""
        if len(test_sentences) < 2:
            return 0.0

        self.model.eval()
        similarities = []

        with torch.no_grad():
            for i in range(len(test_sentences) - 1):
                emb1 = self._get_bert_embeddings(test_sentences[i])['pooled_embeddings']
                emb2 = self._get_bert_embeddings(test_sentences[i + 1])['pooled_embeddings']
                v1 = torch.tensor(emb1)
                v2 = torch.tensor(emb2)
                # Ensure correct shape [1, hidden]
                if v1.dim() == 1:
                    v1 = v1.unsqueeze(0)
                if v2.dim() == 1:
                    v2 = v2.unsqueeze(0)
                sim = torch.cosine_similarity(v1, v2).mean().item()
                similarities.append(sim)

        return float(np.mean(similarities)) if similarities else 0.0
    
    def _calculate_embedding_quality(self, test_sentences: List[str]) -> float:
        """Calculate embedding quality score."""
        if not test_sentences:
            return 0.0
        
        self.model.eval()
        embeddings = []
        
        with torch.no_grad():
            for sentence in test_sentences:
                if self.model_type == "bert":
                    emb = self._get_bert_embeddings(sentence)['pooled_embeddings']
                    embeddings.append(emb)
        
        if not embeddings:
            return 0.0
        
        # Calculate embedding diversity
        embeddings = np.array(embeddings)
        mean_embedding = np.mean(embeddings, axis=0)
        distances = [np.linalg.norm(emb - mean_embedding) for emb in embeddings]
        
        # Quality score based on embedding diversity
        quality_score = np.std(distances) / (np.mean(distances) + 1e-8)
        
        return quality_score
    
    def _calculate_training_metrics(self, sentences: List[str], training_losses: List[float]) -> Dict[str, float]:
        """Calculate training metrics."""
        return {
            'training_sentences': len(sentences),
            'model_type': self.model_type,
            'model_name': self.model_name,
            'final_loss': training_losses[-1] if training_losses else 0.0,
            'min_loss': min(training_losses) if training_losses else 0.0
        }
    
    def _get_model_specific_data(self) -> Dict[str, Any]:
        """Get model-specific data for saving."""
        return {
            'model_type': self.model_type,
            'model_name': self.model_name,
            'device': str(self.device)
        }
    
    def _load_model_specific_data(self, model_data: Dict[str, Any]):
        """Load model-specific data from saved model."""
        self.model_type = model_data.get('model_type', 'bert')
        self.model_name = model_data.get('model_name', 'bert-base-uncased')
        device_str = model_data.get('device', 'cpu')
        self.device = torch.device(device_str)
    
    def _reset_model_specific_data(self):
        """Reset model-specific data."""
        self.model = None
        self.tokenizer = None
        self._model_specific_data = {}
