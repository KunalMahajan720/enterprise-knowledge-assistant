
from abc import ABC, abstractmethod


class LLMProviderError(Exception):
    """Raised when an LLM provider fails to generate a response."""


class BaseLLMProvider(ABC):
    """
    Abstract interface for Large Language Model providers.

    Every LLM provider must implement the generate() method.
    This allows us to switch between Groq, Gemini, or other
    providers without changing the RAG pipeline.
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """
        Generate a response using the configured LLM.

        Args:
            prompt: User prompt containing the question and context.
            system_prompt: Optional instructions describing the
                assistant's behavior.

        Returns:
            Generated text response.

        Raises:
            ValueError: If the prompt is empty.
            LLMProviderError: If generation fails.
        """
        raise NotImplementedError(
            "LLM providers must implement generate()."
        )
