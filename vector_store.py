"""
Vector database management using ChromaDB
"""
import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
import numpy as np
from typing import List, Dict, Any, Optional
from config import vector_config
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStore:
    """Manages vector database operations"""
    
    def __init__(self, persist_directory: str = None, collection_name: str = None):
        self.persist_directory = persist_directory or vector_config.PERSIST_DIRECTORY
        self.collection_name = collection_name or vector_config.COLLECTION_NAME
        
        # Create persist directory if it doesn't exist
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Initialize Chroma client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
        logger.info(f"Vector store initialized at {self.persist_directory}")
    
    def _get_or_create_collection(self) -> chromadb.Collection:
        """Get existing collection or create a new one"""
        try:
            collection = self.client.get_collection(self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
            return collection
        except (ValueError, NotFoundError):
            logger.info(f"Creating new collection: {self.collection_name}")
            return self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}  # Cosine similarity
            )
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to the vector store
        Each document should have: text, embedding, metadata
        """
        if not documents:
            logger.warning("No documents to add")
            return
        
        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        metadatas = []
        documents_list = []
        
        for i, doc in enumerate(documents):
            if "embedding" not in doc or doc["embedding"] is None:
                logger.warning(f"Document {i} has no embedding, skipping")
                continue
            
            doc_id = f"doc_{i}_{hash(doc['text'][:50]) & 0xffffffff}"
            ids.append(doc_id)
            embeddings.append(doc["embedding"].tolist())
            metadatas.append(doc.get("metadata", {}))
            documents_list.append(doc["text"])
        
        if not ids:
            logger.warning("No valid documents with embeddings")
            return
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents_list
        )
        
        logger.info(f"Added {len(ids)} documents to vector store")
    
    def similarity_search(
        self, 
        query_embedding: np.ndarray, 
        k: int = None,
        score_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents using query embedding
        Returns list of documents with similarity scores
        """
        k = k or vector_config.SIMILARITY_TOP_K
        score_threshold = score_threshold or vector_config.SCORE_THRESHOLD
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        
        # Process results
        retrieved_docs = []
        if results["documents"] and results["documents"][0]:
            for i, (doc_text, metadata, distance) in enumerate(
                zip(results["documents"][0], 
                    results["metadatas"][0], 
                    results["distances"][0])
            ):
                # Convert distance to similarity score (cosine similarity)
                # ChromaDB returns cosine distance, convert to similarity
                similarity_score = 1 - distance
                
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        "text": doc_text,
                        "metadata": metadata,
                        "similarity_score": similarity_score
                    })
        
        # Sort by similarity score (highest first)
        retrieved_docs.sort(key=lambda x: x["similarity_score"], reverse=True)
        
        return retrieved_docs
    
    def delete_collection(self) -> None:
        """Delete the current collection"""
        self.client.delete_collection(self.collection_name)
        logger.info(f"Deleted collection: {self.collection_name}")
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection"""
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "persist_directory": self.persist_directory
        }
    
    def clear_collection(self) -> None:
        """Clear all documents from the collection"""
        self.collection.delete(where={})  # Empty filter deletes all
        logger.info("Cleared all documents from collection")