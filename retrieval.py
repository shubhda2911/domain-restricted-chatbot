"""
Retrieval system for fetching relevant context
"""
from typing import List, Dict, Any, Optional
from config import vector_config
from embeddings import EmbeddingGenerator
from vector_store import VectorStore
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ContextRetriever:
    """Handles retrieval of relevant context for queries"""
    
    def __init__(self, embedding_generator: EmbeddingGenerator, vector_store: VectorStore):
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store
    
    def retrieve_relevant_context(self, query: str, k: int = None) -> str:
        """
        Retrieve relevant context for a query
        Returns concatenated relevant texts
        """
        # Generate embedding for query
        query_embedding = self.embedding_generator.generate_single_embedding(query)
        
        # Search for similar documents
        retrieved_docs = self.vector_store.similarity_search(
            query_embedding, 
            k=k or vector_config.SIMILARITY_TOP_K
        )
        
        if not retrieved_docs:
            logger.info("No relevant documents found for query")
            return ""
        
        # Build context string
        context_parts = []
        for i, doc in enumerate(retrieved_docs):
            source = doc["metadata"].get("source", "Unknown")
            score = doc["similarity_score"]
            context_parts.append(
                f"[Source: {source}, Relevance: {score:.3f}]\n"
                f"{doc['text']}\n"
            )
        
        # Join all contexts
        full_context = "\n---\n".join(context_parts)
        
        # Log retrieval results
        logger.info(f"Retrieved {len(retrieved_docs)} documents for query")
        logger.info(f"Top similarity score: {retrieved_docs[0]['similarity_score']:.3f}")
        
        return full_context
    
    def is_query_relevant(self, query: str, min_similarity: float = None) -> bool:
        """
        Check if query has relevant content in the knowledge base
        Returns True if at least one document meets similarity threshold
        """
        min_similarity = min_similarity or vector_config.SCORE_THRESHOLD
        
        query_embedding = self.embedding_generator.generate_single_embedding(query)
        retrieved_docs = self.vector_store.similarity_search(
            query_embedding, 
            k=1,  # Just need to check if anything is relevant
            score_threshold=min_similarity
        )
        
        return len(retrieved_docs) > 0
    
    def get_retrieval_stats(self, query: str) -> Dict[str, Any]:
        """Get statistics about retrieval for a query"""
        query_embedding = self.embedding_generator.generate_single_embedding(query)
        retrieved_docs = self.vector_store.similarity_search(query_embedding)
        
        stats = {
            "query": query,
            "total_retrieved": len(retrieved_docs),
            "top_scores": [],
            "sources": set()
        }
        
        for doc in retrieved_docs[:3]:  # Top 3
            stats["top_scores"].append(doc["similarity_score"])
            stats["sources"].add(doc["metadata"].get("source", "Unknown"))
        
        stats["sources"] = list(stats["sources"])
        
        return stats