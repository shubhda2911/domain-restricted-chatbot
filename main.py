"""
Main application for domain-restricted chatbot
"""
import argparse
import sys
from typing import Optional
from config import model_config, vector_config, data_config
from data_ingestion import DataIngestor
from embeddings import EmbeddingGenerator
from vector_store import VectorStore
from retrieval import ContextRetriever
from response_generator import ResponseGenerator
from safety_guardrails import SafetyGuardrails
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chatbot.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class DomainRestrictedChatbot:
    """Main chatbot class integrating all components"""
    
    def __init__(self, documents_directory: str = "./data/documents"):
        self.documents_directory = documents_directory
        
        # Initialize components
        logger.info("Initializing chatbot components...")
        
        self.data_ingestor = DataIngestor()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore()
        self.retriever = ContextRetriever(self.embedding_generator, self.vector_store)
        self.response_generator = ResponseGenerator()
        self.safety_guardrails = SafetyGuardrails()
        
        # State tracking
        self.is_initialized = False
        
        logger.info("Chatbot initialized")
    
    def initialize_knowledge_base(self, force_rebuild: bool = False) -> None:
        """
        Initialize or rebuild the knowledge base
        """
        if force_rebuild:
            logger.info("Force rebuilding knowledge base...")
            self.vector_store.clear_collection()
        
        # Check if vector store already has data
        collection_info = self.vector_store.get_collection_info()
        if collection_info["document_count"] > 0 and not force_rebuild:
            logger.info(f"Knowledge base already has {collection_info['document_count']} documents")
            self.is_initialized = True
            return
        
        # Load and process documents
        logger.info(f"Loading documents from {self.documents_directory}...")
        documents = self.data_ingestor.load_documents(self.documents_directory)
        
        if not documents:
            logger.warning("No documents loaded. Please add documents to the data directory.")
            return
        
        # Validate documents
        documents = self.data_ingestor.validate_documents(documents)
        logger.info(f"Loaded {len(documents)} document chunks")
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        documents_with_embeddings = self.embedding_generator.batch_generate(documents)
        
        # Count successful embeddings
        successful_embeddings = sum(1 for doc in documents_with_embeddings 
                                   if doc.get("embedding") is not None)
        logger.info(f"Generated embeddings for {successful_embeddings}/{len(documents)} documents")
        
        # Add to vector store
        logger.info("Adding documents to vector store...")
        self.vector_store.add_documents(documents_with_embeddings)
        
        self.is_initialized = True
        logger.info(f"Knowledge base initialized with {successful_embeddings} documents")
    
    def process_query(self, query: str) -> str:
        """
        Process a user query and return a response
        """
        # Check initialization
        if not self.is_initialized:
            return "Chatbot is not initialized. Please initialize the knowledge base first."
        
        # Validate query with safety guardrails
        is_valid, rejection_reason = self.safety_guardrails.validate_query(query)
        self.safety_guardrails.log_query(query, is_valid, rejection_reason)
        
        if not is_valid:
            return model_config.REFUSAL_PHRASE
        
        # Check if query has relevant context
        has_relevant_context = self.retriever.is_query_relevant(query)
        
        # Enforce domain restriction
        restriction_result = self.safety_guardrails.enforce_domain_restriction(
            query, has_relevant_context
        )
        
        if restriction_result:
            return restriction_result
        
        # Retrieve relevant context
        context = self.retriever.retrieve_relevant_context(query)
        
        # Generate response
        response = self.response_generator.generate_response(query, context)
        
        # Validate response
        if not self.safety_guardrails.validate_response(response, context):
            response = model_config.REFUSAL_PHRASE
        
        return response
    
    def interactive_chat(self) -> None:
        """
        Start an interactive chat session
        """
        if not self.is_initialized:
            print("Initializing knowledge base...")
            self.initialize_knowledge_base()
        
        print("\n" + "="*60)
        print("Domain-Restricted Educational Chatbot")
        print("="*60)
        print("Type 'quit' or 'exit' to end the session.")
        print("Type 'stats' to see retrieval statistics.")
        print("="*60)
        
        while True:
            try:
                query = input("\nYou: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                elif query.lower() == 'stats':
                    # Show some statistics
                    info = self.vector_store.get_collection_info()
                    print(f"\nKnowledge Base Stats:")
                    print(f"- Documents: {info['document_count']}")
                    print(f"- Collection: {info['collection_name']}")
                    continue
                
                elif not query:
                    continue
                
                # Process query
                print("\nAssistant: ", end="", flush=True)
                response = self.process_query(query)
                print(response)
                
            except KeyboardInterrupt:
                print("\n\nSession interrupted. Goodbye!")
                break
            except Exception as e:
                logger.error(f"Error in chat session: {e}")
                print("An error occurred. Please try again.")
    
    def get_system_info(self) -> dict:
        """Get system information"""
        collection_info = self.vector_store.get_collection_info()
        model_info = self.response_generator.get_model_info()
        
        return {
            "initialized": self.is_initialized,
            "vector_store": collection_info,
            "model": model_info,
            "embedding_model": model_config.EMBEDDING_MODEL,
            "safety_configured": bool(self.safety_guardrails.domain_keywords)
        }


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Domain-Restricted Educational Chatbot")
    parser.add_argument("--init", action="store_true", 
                       help="Initialize or rebuild the knowledge base")
    parser.add_argument("--data-dir", type=str, default="./data/documents",
                       help="Directory containing educational documents")
    parser.add_argument("--interactive", action="store_true",
                       help="Start interactive chat session")
    parser.add_argument("--query", type=str,
                       help="Process a single query (non-interactive)")
    parser.add_argument("--force-rebuild", action="store_true",
                       help="Force rebuild of the knowledge base")
    parser.add_argument("--info", action="store_true",
                       help="Show system information")
    
    args = parser.parse_args()
    
    # Create chatbot instance
    chatbot = DomainRestrictedChatbot(documents_directory=args.data_dir)
    
    # Initialize knowledge base if requested
    if args.init or args.force_rebuild or args.interactive or args.query:
        chatbot.initialize_knowledge_base(force_rebuild=args.force_rebuild)
    
    # Handle commands
    if args.info:
        info = chatbot.get_system_info()
        print("\nSystem Information:")
        for key, value in info.items():
            print(f"{key}: {value}")
    
    elif args.query:
        response = chatbot.process_query(args.query)
        print(f"\nQuery: {args.query}")
        print(f"Response: {response}")
    
    elif args.interactive:
        chatbot.interactive_chat()
    
    else:
        # Default: show help if no action specified
        parser.print_help()


if __name__ == "__main__":
    main()