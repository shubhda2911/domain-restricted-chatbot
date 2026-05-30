"""
Configuration settings for the domain-restricted chatbot
"""
import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelConfig:
    """Model configuration settings"""
    # Choose one of these models
    MODEL_NAME: str = "google/flan-t5-large"  # Good balance of size and performance
    # Alternatives:
    # "mistralai/Mistral-7B-Instruct-v0.1"  # Requires more RAM
    # "meta-llama/Llama-2-7b-chat-hf"  # Requires authorization
    # "microsoft/phi-2"  # Small but capable
    
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    MAX_CONTEXT_LENGTH: int = 512
    TEMPERATURE: float = 0.1  # Low temperature for factual responses
    MAX_NEW_TOKENS: int = 200

@dataclass
class VectorStoreConfig:
    """Vector database configuration"""
    VECTOR_DB_TYPE: str = "chroma"  # or "faiss"
    COLLECTION_NAME: str = "educational_content"
    PERSIST_DIRECTORY: str = "./vector_store"
    SIMILARITY_TOP_K: int = 3
    SCORE_THRESHOLD: float = 0.3  # Lower threshold for better retrieval

@dataclass
class DataConfig:
    """Data ingestion configuration"""
    SUPPORTED_EXTENSIONS = ['.pdf', '.txt', '.docx', '.json', '.csv']
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    DATABASE_PATH: Optional[str] = "./data/database.json"

class SafetyConfig:
    """Safety and guardrail settings"""
    REFUSAL_PHRASE = "I am only trained to answer questions based on the provided educational and database content."
    DOMAIN_KEYWORDS = []  # Can be populated with domain-specific terms
    MAX_QUERY_LENGTH: int = 200

# Global configurations
model_config = ModelConfig()
vector_config = VectorStoreConfig()
data_config = DataConfig()
safety_config = SafetyConfig()