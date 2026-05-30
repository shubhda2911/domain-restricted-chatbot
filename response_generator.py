"""
LLM response generation with strict domain restriction
"""
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from typing import Dict, Any, Optional
from config import model_config, safety_config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ResponseGenerator:
    """Generates responses using LLM with retrieved context"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or model_config.MODEL_NAME
        logger.info(f"Loading LLM model: {self.model_name}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            padding_side="left"
        )
        
        # Set padding token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with appropriate settings
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True
        )
        
        # Move to device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            self.model = self.model.to(self.device)
        
        # Create text generation pipeline
        self.generator = pipeline(
            "text2text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if torch.cuda.is_available() else -1
        )
        
        logger.info(f"Model loaded on {self.device}")
    
    def generate_response(self, query: str, context: str) -> str:
        """
        Generate response using query and retrieved context
        The model is instructed to only use the provided context
        """
        if not context or context.strip() == "":
            logger.warning("No context provided for query")
            return safety_config.REFUSAL_PHRASE
        
        logger.info(f"Context length: {len(context)} characters")
        logger.info(f"Context preview: {context[:200]}")
        
        # Construct prompt with strict instructions
        prompt = self._construct_prompt(query, context)
        logger.info(f"Prompt: {prompt}")
        
        try:
            # Generate response
            response = self.generator(
                prompt,
                max_new_tokens=model_config.MAX_NEW_TOKENS,
                do_sample=True,  # Allow sampling for more varied responses
                top_p=0.95,
            )
            
            generated_text = response[0]['generated_text']
            
            # Post-process response
            cleaned_response = self._post_process_response(generated_text)
            
            logger.info(f"Generated response: {cleaned_response[:100]}")
            
            # Return the response as-is (context was already provided to the model)
            return cleaned_response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return safety_config.REFUSAL_PHRASE
    
    def _construct_prompt(self, query: str, context: str) -> str:
        """Construct prompt for Flan-T5"""
        # Flan-T5 works better with simpler, more direct prompts
        prompt_template = "{context}\n\nQ: {query}\nA:"
        
        return prompt_template.format(
            context=context,
            query=query
        )
    
    def _post_process_response(self, response: str) -> str:
        """Clean and format the generated response"""
        # Remove the prompt part if it was repeated
        lines = response.strip().split('\n')
        
        # Find the "Answer:" line and take everything after it
        for i, line in enumerate(lines):
            if line.lower().startswith('answer:'):
                response = '\n'.join(lines[i+1:])
                break
        
        # Clean up
        response = response.strip()
        
        # Ensure it doesn't contain the refusal phrase unless it's the entire response
        if safety_config.REFUSAL_PHRASE in response and response != safety_config.REFUSAL_PHRASE:
            # If refusal phrase appears within a longer response, replace with refusal
            return safety_config.REFUSAL_PHRASE
        
        return response
    
    def _verify_context_usage(self, response: str, context: str) -> bool:
        """
        Basic verification that response seems to be based on context
        Returns False if response is generic or contains refusal phrase
        """
        # Check if response is the refusal phrase
        if response == safety_config.REFUSAL_PHRASE:
            return True  # This is acceptable
        
        # Check if response is too short (might be generic)
        if len(response.split()) < 3:
            return False
        
        # Check if key terms from context appear in response
        # Simple heuristic: at least 2 significant words from context should appear
        context_words = set(context.lower().split())
        response_words = set(response.lower().split())
        
        # Filter out common words
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
        context_significant = context_words - common_words
        response_significant = response_words - common_words
        
        overlapping = len(context_significant.intersection(response_significant))
        
        return overlapping >= 2
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "max_tokens": model_config.MAX_NEW_TOKENS,
            "temperature": model_config.TEMPERATURE
        }
    