import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnToIndicTranslator:
    def __init__(self, target_lang: str = "hi", model_name: str = "ai4bharat/indictrans2-indic-en-1B"):
        """
        Initialize the translator with better error handling and resource management.
        
        Args:
            target_lang: Target language code (default: "hi" for Hindi)
            model_name: HuggingFace model name for translation
        """
        self.target_lang = target_lang
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_initialized = False
        
        # Initialize with error handling
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the translation model with comprehensive error handling."""
        try:
            logger.info(f"Initializing translation model: {self.model_name}")
            logger.info(f"Using device: {self.device}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            
            # Load model
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            
            # Move model to appropriate device
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode
            
            self.is_initialized = True
            logger.info("Translation model initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize translation model: {e}")
            self.is_initialized = False
            # Set fallback values
            self.tokenizer = None
            self.model = None
    
    def translate(self, text: str, max_length: int = 256) -> str:
        """
        Translate text from English to target language.
        
        Args:
            text: Input text to translate
            max_length: Maximum length for input/output sequences
            
        Returns:
            Translated text, or original text if translation fails
        """
        # Input validation
        if not text or not isinstance(text, str):
            logger.warning("Invalid input text for translation")
            return text or ""
        
        # Check if model is initialized
        if not self.is_initialized or not self.tokenizer or not self.model:
            logger.warning("Translation model not initialized, returning original text")
            return text
        
        # Skip translation if text is too short or already in target script
        if len(text.strip()) < 3:
            return text
            
        try:
            # Preprocess text
            text = text.strip()
            if len(text) > 500:  # Limit very long texts
                logger.warning("Text too long, truncating for translation")
                text = text[:500]
            
            # Tokenize input
            inputs = self.tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                max_length=max_length,
                padding=True
            ).to(self.device)
            
            # Generate translation
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    forced_bos_token_id=self.tokenizer.get_lang_id(self.target_lang),
                    max_length=max_length,
                    num_beams=4,  # Use beam search for better quality
                    early_stopping=True,
                    do_sample=False
                )
            
            # Decode output
            translated_text = self.tokenizer.batch_decode(
                outputs, 
                skip_special_tokens=True
            )[0]
            
            # Post-process
            translated_text = translated_text.strip()
            
            if not translated_text:
                logger.warning("Empty translation result, returning original text")
                return text
            
            logger.debug(f"Translation: '{text}' -> '{translated_text}'")
            return translated_text
            
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            return text  # Return original text on failure
    
    def is_available(self) -> bool:
        """Check if translation service is available."""
        return self.is_initialized and self.tokenizer is not None and self.model is not None
    
    def get_device_info(self) -> dict:
        """Get information about the device being used."""
        return {
            "device": self.device,
            "cuda_available": torch.cuda.is_available(),
            "model_initialized": self.is_initialized
        }

# Initialize translator instance with error handling
try:
    translator_hi = EnToIndicTranslator(target_lang="hi")
    logger.info("Hindi translator initialized successfully")
except Exception as e:
    logger.error(f"Failed to create translator instance: {e}")
    translator_hi = None

# Utility function for safe translation
def safe_translate(text: str, fallback_text: Optional[str] = None) -> str:
    """
    Safely translate text with fallback options.
    
    Args:
        text: Text to translate
        fallback_text: Fallback text if translation fails
        
    Returns:
        Translated text or fallback
    """
    if translator_hi and translator_hi.is_available():
        try:
            return translator_hi.translate(text)
        except Exception as e:
            logger.error(f"Safe translation failed: {e}")
    
    return fallback_text if fallback_text is not None else text