
from unittest.mock import MagicMock

import pytest

from src.rag_pipeline import (
    NO_CONTEXT_ANSWER,
    RAGPipeline,
    RAGResponse,
)
from src.llm.base import LLMProviderError


@pytest.fixture
def mock_semantic_search():
    return MagicMock()


@pytest.fixture
def mock_llm_provider():
    provider = MagicMock()

    provider.generate.return_value = (
        "Employees receive 20 paid leaves annually."
    )

    return provider


@pytest.fixture
def sample_results():
    return [
        {
            "id": "hr_policy.txt::chunk::0",
            "text": "Employees receive 20 paid leaves annually.",
            "metadata": {
                "source": "hr_policy.txt",
                "chunk_index": 0,
            },
            "distance": 0.2,
        },
        {
            "id": "hr_policy.txt::chunk::1",
            "text": "Planned leave requires two days notice.",
            "metadata": {
                "source": "hr_policy.txt",
                "chunk_index": 1,
            },
            "distance": 0.3,
        },
        {
            "id": "it_support.txt::chunk::0",
            "text": "Employees can contact IT support.",
            "metadata": {
                "source": "it_support.txt",
                "chunk_index": 0,
            },
            "distance": 0.4,
        },
    ]


@pytest.fixture
def rag_pipeline(mock_semantic_search, mock_llm_provider):
    return RAGPipeline(
        semantic_search=mock_semantic_search,
        llm_provider=mock_llm_provider,
        top_k=3,
    )


def test_rag_pipeline_initialization(rag_pipeline):
    assert rag_pipeline.top_k == 3


def test_invalid_top_k_raises_error(
    mock_semantic_search,
    mock_llm_provider,
):
    with pytest.raises(ValueError):
        RAGPipeline(
            semantic_search=mock_semantic_search,
            llm_provider=mock_llm_provider,
            top_k=0,
        )


def test_empty_question_raises_error(rag_pipeline):
    with pytest.raises(ValueError):
        rag_pipeline.answer_question("   ")


def test_retrieve_context(
    rag_pipeline,
    mock_semantic_search,
    sample_results,
):
    mock_semantic_search.search.return_value = sample_results

    results = rag_pipeline.retrieve_context(
        "What is the leave policy?"
    )

    assert len(results) == 3

    mock_semantic_search.search.assert_called_once_with(
        query="What is the leave policy?",
        top_k=3,
    )


def test_build_context(rag_pipeline, sample_results):
    context = rag_pipeline.build_context(sample_results)

    assert "Employees receive 20 paid leaves annually." in context
    assert "hr_policy.txt" in context
    assert "it_support.txt" in context
    assert "Chunk: 0" in context


def test_build_context_skips_empty_text(rag_pipeline):
    results = [
        {
            "text": " ",
            "metadata": {"source": "empty.txt"},
        }
    ]

    assert rag_pipeline.build_context(results) == ""


def test_build_prompt(rag_pipeline):
    prompt = rag_pipeline.build_prompt(
        question="What is the leave policy?",
        context="Employees receive 20 paid leaves annually.",
    )

    assert "What is the leave policy?" in prompt
    assert "Employees receive 20 paid leaves annually." in prompt


def test_extract_unique_sources(rag_pipeline, sample_results):
    sources = rag_pipeline._extract_sources(sample_results)

    assert sources == (
        "hr_policy.txt",
        "it_support.txt",
    )


def test_no_results_returns_fallback_answer(
    rag_pipeline,
    mock_semantic_search,
    mock_llm_provider,
):
    mock_semantic_search.search.return_value = []

    response = rag_pipeline.answer_question(
        "What is the company's salary policy?"
    )

    assert isinstance(response, RAGResponse)
    assert response.answer == NO_CONTEXT_ANSWER
    assert response.sources == ()
    assert response.retrieved_chunks == 0

    mock_llm_provider.generate.assert_not_called()


def test_successful_answer_generation(
    rag_pipeline,
    mock_semantic_search,
    mock_llm_provider,
    sample_results,
):
    mock_semantic_search.search.return_value = sample_results

    response = rag_pipeline.answer_question(
        "What is the leave policy?"
    )

    assert response.answer == (
        "Employees receive 20 paid leaves annually."
    )

    assert response.sources == (
        "hr_policy.txt",
        "it_support.txt",
    )

    assert response.retrieved_chunks == 3

    mock_llm_provider.generate.assert_called_once()


def test_llm_receives_system_prompt(
    rag_pipeline,
    mock_semantic_search,
    mock_llm_provider,
    sample_results,
):
    mock_semantic_search.search.return_value = sample_results

    rag_pipeline.answer_question("What is the leave policy?")

    call_args = mock_llm_provider.generate.call_args

    assert call_args.kwargs["system_prompt"]
    assert "ONLY" in call_args.kwargs["system_prompt"]


def test_empty_llm_response_raises_error(
    rag_pipeline,
    mock_semantic_search,
    mock_llm_provider,
    sample_results,
):
    mock_semantic_search.search.return_value = sample_results
    mock_llm_provider.generate.return_value = "   "

    with pytest.raises(LLMProviderError):
        rag_pipeline.answer_question(
            "What is the leave policy?"
        )

def test_default_max_distance(rag_pipeline):
    assert rag_pipeline.max_distance == 0.75


@pytest.mark.parametrize(
    "invalid_distance",
    [
        -0.1,
        float("nan"),
        float("inf"),
        "0.75",
    ],
)
def test_invalid_max_distance_raises_error(
    mock_semantic_search,
    mock_llm_provider,
    invalid_distance,
):
    with pytest.raises(ValueError):
        RAGPipeline(
            semantic_search=mock_semantic_search,
            llm_provider=mock_llm_provider,
            max_distance=invalid_distance,
        )


def test_retrieve_context_filters_distant_results(
    mock_semantic_search,
    mock_llm_provider,
    sample_results,
):
    mock_semantic_search.search.return_value = sample_results

    pipeline = RAGPipeline(
        semantic_search=mock_semantic_search,
        llm_provider=mock_llm_provider,
        top_k=3,
        max_distance=0.25,
    )

    results = pipeline.retrieve_context(
        "What is the leave policy?"
    )

    assert len(results) == 1
    assert results[0]["distance"] == 0.2
    assert results[0]["metadata"]["source"] == "hr_policy.txt"


def test_distance_equal_to_threshold_is_included(
    mock_semantic_search,
    mock_llm_provider,
    sample_results,
):
    mock_semantic_search.search.return_value = sample_results

    pipeline = RAGPipeline(
        semantic_search=mock_semantic_search,
        llm_provider=mock_llm_provider,
        max_distance=0.3,
    )

    results = pipeline.retrieve_context(
        "What is the leave policy?"
    )

    assert len(results) == 2
    assert all(result["distance"] <= 0.3 for result in results)


def test_no_chunks_within_threshold_returns_fallback(
    mock_semantic_search,
    mock_llm_provider,
    sample_results,
):
    mock_semantic_search.search.return_value = sample_results

    pipeline = RAGPipeline(
        semantic_search=mock_semantic_search,
        llm_provider=mock_llm_provider,
        top_k=3,
        max_distance=0.1,
    )

    response = pipeline.answer_question(
        "What is the leave policy?"
    )

    assert response.answer == NO_CONTEXT_ANSWER
    assert response.sources == ()
    assert response.retrieved_chunks == 0

    mock_llm_provider.generate.assert_not_called()
