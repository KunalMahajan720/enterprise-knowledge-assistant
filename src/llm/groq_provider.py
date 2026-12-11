
from email.mime import message
import os
from random import choices
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from src.llm.base import BaseLLMProvider, LLMProviderError


class GroqProvider(BaseLLMProvider):
    """
    LLM provider implementation using the Groq API.

    API credentials and model configuration are loaded
    from environment variables.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_completion_tokens: int = 1024,
        client: Any | None = None,
    ) -> None:

        # Load variables from the project's .env file.
        load_dotenv()

        self.model = (
            model
            or os.getenv(
                "GROQ_MODEL",
                "llama-3.3-70b-versatile",
            )
        )

        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens

        # Dependency injection allows us to mock the client in tests.
        if client is not None:
            self.client = client

        else:
            resolved_api_key = (
                api_key
                if api_key is not None
                else os.getenv("GROQ_API_KEY")
            )

            if not resolved_api_key or not resolved_api_key.strip():
                raise ValueError(
                    "GROQ_API_KEY is missing. "
                    "Add it to your .env file."
                )

            self.client = Groq(api_key=resolved_api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """
        Generate text using Groq chat completions.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system instructions.

        Returns:
            Generated response as a string.

        Raises:
            ValueError: If the prompt is empty.
            LLMProviderError: If the API request fails or
                returns an invalid response.
        """

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        messages: list[dict[str, str]] = []

        if system_prompt and system_prompt.strip():
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt,
                }
            )

        messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_completion_tokens=self.max_completion_tokens,
            )

        except Exception as exc:
            raise LLMProviderError(
                "Groq API request failed. Check your API key, "
                "model access, usage limits, and internet connection."
            ) from exc

        # Validate the response structure.
        choices = getattr(response, "choices", None)

        if not choices:
            raise LLMProviderError(
                "Groq returned an empty response."
            )

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)

        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError(
                "Groq returned an empty or invalid text response."
            )

        return content.strip()
