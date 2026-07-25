"""
Tests for app.rag.reranker.

Verifies reranking logic, score-based filtering, top-k trimming,
and graceful handling of empty inputs. Uses a mock cross-encoder
to avoid downloading the real model in CI.
"""

import os
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from app.rag.reranker import CrossEncoderReranker, RerankerBackend, RerankerFactory


@pytest.fixture(autouse=True)
def _set_env():
    os.environ.setdefault("OPENAI_API_KEY", "sk-test")
    yield
    from app.config import get_settings
    get_settings.cache_clear()


def _make_doc(text: str, page: int = 1) -> Document:
    return Document(
        page_content=text,
        metadata={"page": page, "document_id": "test", "source": "test.pdf"},
    )


def _make_results(texts: list[str]) -> list[tuple[Document, float]]:
    """Create fake retrieval results with descending initial scores."""
    return [
        (_make_doc(t, page=i + 1), 0.9 - i * 0.1)
        for i, t in enumerate(texts)
    ]


class TestCrossEncoderReranker:

    @patch("app.rag.reranker.CrossEncoderReranker._load_model")
    def test_rerank_reorders_by_score(self, mock_load):
        """Reranker should reorder documents by cross-encoder score."""
        reranker = CrossEncoderReranker()
        # Simulate a loaded model
        reranker._model = MagicMock()
        # Cross-encoder scores: doc3 > doc1 > doc2
        reranker._model.predict.return_value = [0.5, 0.2, 0.9]

        results = _make_results(["doc1", "doc2", "doc3"])
        reranked = reranker.rerank("query", results)

        assert len(reranked) == 3
        assert reranked[0][0].page_content == "doc3"  # Highest score
        assert reranked[1][0].page_content == "doc1"
        assert reranked[2][0].page_content == "doc2"

    @patch("app.rag.reranker.CrossEncoderReranker._load_model")
    def test_rerank_top_k(self, mock_load):
        """top_k should trim results after reranking."""
        reranker = CrossEncoderReranker()
        reranker._model = MagicMock()
        reranker._model.predict.return_value = [0.9, 0.7, 0.5, 0.3]

        results = _make_results(["a", "b", "c", "d"])
        reranked = reranker.rerank("query", results, top_k=2)

        assert len(reranked) == 2

    @patch("app.rag.reranker.CrossEncoderReranker._load_model")
    def test_rerank_min_score_filter(self, mock_load):
        """min_score should filter out low-scoring documents."""
        reranker = CrossEncoderReranker()
        reranker._model = MagicMock()
        reranker._model.predict.return_value = [0.8, 0.1, 0.6]

        results = _make_results(["high", "low", "medium"])
        reranked = reranker.rerank("query", results, min_score=0.5)

        assert len(reranked) == 2
        scores = [s for _, s in reranked]
        assert all(s >= 0.5 for s in scores)

    @patch("app.rag.reranker.CrossEncoderReranker._load_model")
    def test_rerank_empty_input(self, mock_load):
        """Empty input should return empty output without calling model."""
        reranker = CrossEncoderReranker()
        reranker._model = MagicMock()

        result = reranker.rerank("query", [])
        assert result == []
        reranker._model.predict.assert_not_called()

    @patch("app.rag.reranker.CrossEncoderReranker._load_model")
    def test_scores_are_float(self, mock_load):
        """Returned scores should be Python floats."""
        reranker = CrossEncoderReranker()
        reranker._model = MagicMock()
        reranker._model.predict.return_value = [0.75]

        results = _make_results(["doc"])
        reranked = reranker.rerank("query", results)

        assert isinstance(reranked[0][1], float)


class TestRerankerFactory:

    def test_none_backend_returns_none(self):
        result = RerankerFactory.get_reranker(RerankerBackend.NONE)
        assert result is None

    def test_cross_encoder_returns_instance(self):
        # Reset singleton
        RerankerFactory._instance = None
        reranker = RerankerFactory.get_reranker(RerankerBackend.CROSS_ENCODER)
        assert isinstance(reranker, CrossEncoderReranker)

    def test_singleton_pattern(self):
        RerankerFactory._instance = None
        r1 = RerankerFactory.get_reranker(RerankerBackend.CROSS_ENCODER)
        r2 = RerankerFactory.get_reranker(RerankerBackend.CROSS_ENCODER)
        assert r1 is r2
        RerankerFactory._instance = None  # Cleanup
