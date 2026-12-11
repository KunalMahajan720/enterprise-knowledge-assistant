
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.llm.base import LLMProviderError
from src.llm.groq_provider import GroqProvider


@pytest.fixture
def mock_client():
    """Create a mocked Groq API client."""

    return MagicMock()


@pytest.fixture
def provider(mock_client):
    """Create a GroqProvider with a mocked client."""

    return GroqProvider(
        model="test-model",
        client=mock_client,
    )


def create_response(content):
    """Create a mock Groq completion response."""

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content)
            )
        ]
    )


def test_generate_successfully(provider, mock_client):
    """Verify successful response generation."""

    mock_client.chat.completions.create.return_value = (
        create_response("This is a generated answer.")
    )

    result = provider.generate("Explain RAG")

    assert result == "This is a generated answer."

    mock_client.chat.completions.create.assert_called_once()


def test_generate_with_system_prompt(provider, mock_client):
    """Verify system and user messages are passed correctly."""

    mock_client.chat.completions.create.return_value = (
        create_response("Hello!")
    )

    provider.generate(
        prompt="Hello",
        system_prompt="You are a helpful assistant.",
    )

    call_args = mock_client.chat.completions.create.call_args

    messages = call_args.kwargs["messages"]

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_empty_prompt_raises_error(provider):
    """An empty prompt should not call the API."""

    with pytest.raises(ValueError):
        provider.generate("   ")


def test_missing_api_key_raises_error(monkeypatch):
    """Missing API key should prevent client initialization."""

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqProvider(api_key="")


def test_api_failure_raises_provider_error(
    provider,
    mock_client,
):
    """API failures should be wrapped in a custom exception."""

    mock_client.chat.completions.create.side_effect = (
        RuntimeError("Connection failed")
    )

    with pytest.raises(LLMProviderError):
        provider.generate("Explain Python")


def test_empty_response_raises_error(provider, mock_client):
    """An empty response should raise an exception."""

    mock_client.chat.completions.create.return_value = (
        SimpleNamespace(choices=[])
    )

    with pytest.raises(LLMProviderError):
        provider.generate("Explain Python")


def test_empty_generated_content_raises_error(
    provider,
    mock_client,
):
    """An empty generated answer should be rejected."""

    mock_client.chat.completions.create.return_value = (
        create_response("   ")
    )

    with pytest.raises(LLMProviderError):
        provider.generate("Explain Python")
