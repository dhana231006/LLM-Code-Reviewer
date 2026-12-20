"""
Model-agnostic LLM Gateway.

Currently implements Google Gemini (free tier).
Adding a new provider = subclass LLMProvider, no other changes needed.
"""

from abc import ABC, abstractmethod
import google.generativeai as genai
from config.settings import GEMINI_API_KEY, GEMINI_MODEL


class LLMProvider(ABC):
    """Abstract base class for any LLM provider."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Generate a response from the LLM."""
        ...


class GeminiProvider(LLMProvider):
    """Google Gemini API provider (free tier)."""

    def __init__(self, api_key: str = GEMINI_API_KEY, model: str = GEMINI_MODEL):
        self.api_key = api_key
        self.model_name = model
        self.model = None
        self._is_configured = False
        
        if api_key:
            self._configure(api_key)

    def _configure(self, api_key: str):
        """Internal configuration of the Google AI library."""
        try:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=None,
            )
            self._is_configured = True
        except Exception as e:
            self._is_configured = False
            raise e

    def is_configured(self) -> bool:
        """Check if the provider has a valid API key."""
        return self._is_configured

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """
        Generate a response from Gemini with exponential backoff for rate limits.
        """
        if not self._is_configured:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please provide it in the sidebar or .env file."
            )

        # Exponential Backoff Logic
        max_retries = 3
        base_delay = 2  # seconds
        
        for attempt in range(max_retries):
            try:
                # If a system prompt is provided, create a model instance with it
                if system_prompt:
                    model = genai.GenerativeModel(
                        model_name=self.model_name,
                        system_instruction=system_prompt,
                    )
                else:
                    model = self.model

                response = model.generate_content(prompt)
                return response.text
                
            except Exception as e:
                error_msg = str(e).lower()
                is_rate_limit = "429" in error_msg or "quota" in error_msg or "resource_exhausted" in error_msg
                
                if is_rate_limit and attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    from utils.logger import logger
                    logger.warning(f"Rate limit hit. Retrying in {delay}s... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(delay)
                    continue
                else:
                    raise e


def get_llm(provider: str = "gemini") -> LLMProvider:
    """Factory function to get the configured LLM provider."""
    providers = {
        "gemini": GeminiProvider,
    }
    if provider not in providers:
        raise ValueError(f"Unknown provider '{provider}'. Available: {list(providers.keys())}")
    return providers[provider]()
