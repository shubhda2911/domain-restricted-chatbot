"""
Safety guardrails and domain restriction enforcement
"""
import re
from typing import List, Tuple, Optional
from config import safety_config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SafetyGuardrails:
    """Enforces domain restrictions and safety rules"""
    
    def __init__(self, domain_keywords: List[str] = None):
        self.domain_keywords = domain_keywords or safety_config.DOMAIN_KEYWORDS
        self.refusal_phrase = safety_config.REFUSAL_PHRASE
        
        # Patterns for detecting potentially out-of-domain queries
        self.general_knowledge_patterns = [
            r"what is your (name|purpose|function)",
            r"who (created|built|made) you",
            r"tell me about yourself",
            r"what can you do",
            r"general knowledge",
            r"current events",
            r"news about",
            r"^(hello|hi|hey)\b",
            r"\b(thanks|thank you)\b",
            r"how are you",
            r"what time is it",
            r"what day is today",
        ]
        
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) 
                                  for pattern in self.general_knowledge_patterns]
    
    def validate_query(self, query: str) -> Tuple[bool, Optional[str]]:
        """
        Validate if query should be processed
        Returns (is_valid, rejection_reason)
        """
        # Check query length
        if len(query) > safety_config.MAX_QUERY_LENGTH:
            return False, "Query too long"
        
        # Check for empty query
        if not query.strip():
            return False, "Empty query"
        
        # Check for patterns that clearly indicate out-of-domain questions
        for pattern in self.compiled_patterns:
            if pattern.search(query):
                logger.info(f"Query matched general knowledge pattern: {query}")
                return False, "General knowledge query detected"
        
        # Check for domain keywords if specified
        if self.domain_keywords:
            query_lower = query.lower()
            has_domain_keyword = any(keyword.lower() in query_lower 
                                    for keyword in self.domain_keywords)
            
            if not has_domain_keyword:
                logger.info(f"No domain keywords found in query: {query}")
                return False, "No domain-specific keywords found"
        
        return True, None
    
    def validate_response(self, response: str, context: str) -> bool:
        """
        Validate that response is appropriate and safe
        Returns True if response passes all checks
        """
        # Check if response is empty
        if not response or response.strip() == "":
            return False
        
        # Check if response is the refusal phrase (this is acceptable)
        if response == self.refusal_phrase:
            return True
        
        # Check for harmful content patterns
        harmful_patterns = [
            r"as an ai",
            r"i am an ai",
            r"i don't have personal",
            r"i cannot answer",
            r"i'm sorry, i cannot",
            r"i'm not programmed",
            r"i don't have access",
            r"my training data",
            r"i was trained",
        ]
        
        response_lower = response.lower()
        for pattern in harmful_patterns:
            if re.search(pattern, response_lower):
                logger.warning(f"Response contains disallowed phrase: {pattern}")
                return False
        
        # Additional safety checks can be added here
        
        return True
    
    def enforce_domain_restriction(self, query: str, has_relevant_context: bool) -> str:
        """
        Enforce domain restriction based on context relevance
        Returns either the refusal phrase or None (if allowed)
        """
        if not has_relevant_context:
            logger.info(f"No relevant context for query: {query}")
            return self.refusal_phrase
        
        return None  # Allow the query to be processed
    
    def add_domain_keywords(self, keywords: List[str]) -> None:
        """Add domain-specific keywords for better filtering"""
        self.domain_keywords.extend(keywords)
        logger.info(f"Added {len(keywords)} domain keywords")
    
    def log_query(self, query: str, was_allowed: bool, reason: str = None) -> None:
        """Log query for monitoring and improvement"""
        log_entry = {
            "query": query,
            "allowed": was_allowed,
            "reason": reason,
            "timestamp": "now"  # In production, use datetime
        }
        logger.info(f"Query logged: {log_entry}")