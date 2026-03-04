"""
services/tavily_search.py — поиск в интернете через Tavily API.

Используется как инструмент LLM и через Telegram-команды.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import requests


TAVILY_API_URL = "https://api.tavily.com/search"
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")


class TavilyError(Exception):
    pass


def _ensure_key() -> str:
    if not TAVILY_API_KEY:
        raise TavilyError(
            "Не настроен TAVILY_API_KEY. Добавь его в переменные окружения бота."
        )
    return TAVILY_API_KEY


def raw_search(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
    include_answer: bool = True,
) -> Dict[str, Any]:
    """
    Низкоуровневый запрос к Tavily. Возвращает сырой JSON.
    """
    api_key = _ensure_key()

    payload: Dict[str, Any] = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": search_depth,
        "include_answer": include_answer,
    }

    resp = requests.post(TAVILY_API_URL, json=payload, timeout=30)
    if resp.status_code != 200:
        raise TavilyError(f"Tavily вернул статус {resp.status_code}: {resp.text}")
    data = resp.json()
    if not isinstance(data, dict):
        raise TavilyError("Некорректный формат ответа Tavily.")
    return data


def search_summary(
    query: str,
    max_results: int = 5,
) -> str:
    """
    Возвращает краткий текстовый ответ + список источников.
    """
    try:
        data = raw_search(query=query, max_results=max_results, include_answer=True)
    except TavilyError as e:
        return f"Не удалось выполнить веб-поиск: {e}"
    except Exception as e:  # pragma: no cover
        return f"Неожиданная ошибка Tavily: {e}"

    answer = str(data.get("answer") or "").strip()
    results: List[Dict[str, Any]] = data.get("results") or []

    lines: List[str] = []
    if answer:
        lines.append(answer)

    if results:
        lines.append("\nИсточники:")
        for r in results:
            title = r.get("title") or r.get("url") or "Источник"
            url = r.get("url", "")
            lines.append(f"- {title} — {url}")

    return "\n".join(lines) if lines else "Не удалось найти ничего полезного по этому запросу."

