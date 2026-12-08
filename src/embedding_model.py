"""
Embedding Model Module

Handles the generation of text embeddings using Sentence Transformers
for semantic similarity analysis.
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import torch


class EmbeddingModel:
    """
    Handles text embedding generation using Sentence Transformers.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding model.
        
        Args:
            model_name (str): Name of the Sentence Transformer model to use
        """
        self.model_name = model_name
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
            logging.info(f"Loaded embedding model: {model_name} on {self.device}")
        except Exception as e:
            logging.error(f"Error loading embedding model: {str(e)}")
            raise
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts (List[str]): List of texts to embed
            batch_size (int): Batch size for encoding
            
        Returns:
            np.ndarray: Array of embeddings with shape (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([])
        
        if self.model is None:
            raise RuntimeError("Model not loaded. Please initialize the embedding model first.")
        
        try:
            # Generate embeddings
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=batch_size
            )
            
            logging.info(f"Generated embeddings for {len(texts)} texts")
            return embeddings
            
        except Exception as e:
            logging.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def generate_single_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text (str): Text to embed
            
        Returns:
            np.ndarray: Embedding vector
        """
        return self.generate_embeddings([text])[0]
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embeddings.
        
        Returns:
            int: Embedding dimension
        """
        if self.model is None:
            return 0
        
        # Generate a dummy embedding to get the dimension
        dummy_embedding = self.generate_single_embedding("test")
        return dummy_embedding.shape[0]
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text before embedding generation.
        
        Args:
            text (str): Raw text
            
        Returns:
            str: Preprocessed text
        """
        # Basic text preprocessing
        text = text.strip()
        
        # Remove excessive whitespace
        text = " ".join(text.split())
        
        # Truncate if too long (most models have token limits)
        max_length = 512  # Conservative limit
        if len(text) > max_length:
            text = text[:max_length] + "..."
        
        return text
    
    def batch_process_texts(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """
        Process texts in batches to handle large datasets efficiently.
        
        Args:
            texts (List[str]): List of texts to process
            batch_size (int): Size of each batch
            
        Returns:
            List[np.ndarray]: List of embeddings
        """
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.generate_embeddings(batch)
            embeddings.extend(batch_embeddings)
        
        return embeddings
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dict[str, Any]: Model information
        """
        if self.model is None:
            return {"error": "Model not loaded"}
        
        return {
            "model_name": self.model_name,
            "device": self.device,
            "embedding_dimension": self.get_embedding_dimension(),
            "max_seq_length": getattr(self.model, 'max_seq_length', 'Unknown'),
            "model_type": type(self.model).__name__
        }
    
    def is_available(self) -> bool:
        """
        Check if the model is available and ready to use.
        
        Returns:
            bool: True if model is available
        """
        return self.model is not None


class EmbeddingCache:
    """
    Simple cache for embeddings to avoid recomputing.
    """
    
    def __init__(self, max_size: int = 1000):
        """
        Initialize the embedding cache.
        
        Args:
            max_size (int): Maximum number of cached embeddings
        """
        self.cache = {}
        self.max_size = max_size
    
    def get(self, text: str) -> Optional[np.ndarray]:
        """
        Get cached embedding for a text.
        
        Args:
            text (str): Input text
            
        Returns:
            Optional[np.ndarray]: Cached embedding or None
        """
        return self.cache.get(text)
    
    def set(self, text: str, embedding: np.ndarray):
        """
        Cache an embedding for a text.
        
        Args:
            text (str): Input text
            embedding (np.ndarray): Embedding vector
        """
        if len(self.cache) >= self.max_size:
            # Remove oldest entry (simple FIFO)
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        self.cache[text] = embedding
    
    def clear(self):
        """Clear the cache."""
        self.cache.clear()
    
    def size(self) -> int:
        """
        Get current cache size.
        
        Returns:
            int: Number of cached embeddings
        """
        return len(self.cache) 