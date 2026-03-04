"""
Tests for services/tavily_search.py — we mock requests.post.
"""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import services.tavily_search as tavily


@patch("services.tavily_search.requests.post")
def test_search_summary_formats_answer(mock_post):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "answer": "Это краткий ответ.",
        "results": [
            {"title": "Статья 1", "url": "https://example.com/1"},
            {"title": "Статья 2", "url": "https://example.com/2"},
        ],
    }
    mock_post.return_value = resp

    # Подменяем API-ключ на тестовый, чтобы _ensure_key не упал
    tavily.TAVILY_API_KEY = "test-key"

    text = tavily.search_summary("тестовый запрос", max_results=2)
    assert "Это краткий ответ." in text
    assert "Статья 1" in text
    assert "https://example.com/1" in text


@patch("services.tavily_search.requests.post")
def test_search_summary_handles_error_status(mock_post):
    resp = MagicMock()
    resp.status_code = 500
    resp.text = "Internal error"
    mock_post.return_value = resp

    tavily.TAVILY_API_KEY = "test-key"
    text = tavily.search_summary("тестовый запрос")
    assert "Не удалось выполнить веб-поиск" in text

