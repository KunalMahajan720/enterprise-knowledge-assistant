
import pytest

from src.llm.base import BaseLLMProvider, LLMProviderError


def test_base_provider_cannot_be_instantiated():
    """An abstract provider should not be instantiated directly."""

    with pytest.raises(TypeError):
        BaseLLMProvider()


def test_custom_llm_provider_can_implement_interface():
    """A concrete provider should implement generate()."""

    class MockLLMProvider(BaseLLMProvider):

        def generate(
            self,
            prompt: str,
            system_prompt: str | None = None,
        ) -> str:
            return "Mock generated response"

    provider = MockLLMProvider()

    result = provider.generate("Hello")

    assert result == "Mock generated response"


def test_llm_provider_error_is_custom_exception():
    """Verify that our custom exception works correctly."""

    with pytest.raises(LLMProviderError):
        raise LLMProviderError("API request failed")
