"""
Embedding generation using sentence transformers
"""
import numpy as np
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from config import model_config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Handles text embedding generation and management"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or model_config.EMBEDDING_MODEL
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts
        Returns numpy array of shape (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([])
        
        logger.info(f"Generating embeddings for {len(texts)} texts")
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True  # Normalize for cosine similarity
        )
        return embeddings
    
    def generate_single_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        return self.model.encode([text], convert_to_numpy=True)[0]
    
    def batch_generate(self, documents: List[dict], batch_size: int = 32) -> List[dict]:
        """
        Generate embeddings for documents in batches
        Returns documents with added 'embedding' field
        """
        batched_docs = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            texts = [doc["text"] for doc in batch]
            
            try:
                embeddings = self.generate_embeddings(texts)
                
                for doc, embedding in zip(batch, embeddings):
                    doc["embedding"] = embedding
                    batched_docs.append(doc)
                
                logger.info(f"Processed batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
                
            except Exception as e:
                logger.error(f"Error processing batch: {e}")
                # Add documents without embeddings
                for doc in batch:
                    doc["embedding"] = None
                    batched_docs.append(doc)
        
        return batched_docs
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings"""
        return self.embedding_dim