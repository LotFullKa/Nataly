"""
n8n.py — Модуль интеграции с n8n.

Отвечает за:
- Загрузку маппинга workflow_name → webhook_url из n8n_workflows.json
- Отправку HTTP-запросов на вебхуки n8n
- Предоставление списка доступных воркфлоу для system prompt Gemini
"""

import json
import logging
from pathlib import Path
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

WORKFLOWS_FILE = Path("n8n_workflows.json")

# Кэш загруженных воркфлоу (перезагружается командой /reload_workflows)
_workflows: dict[str, str] = {}


def load_workflows() -> dict[str, str]:
    """Загружает маппинг имя → URL из n8n_workflows.json."""
    global _workflows
    if not WORKFLOWS_FILE.exists():
        logger.warning("n8n_workflows.json не найден. Создай его по образцу n8n_workflows.json.example.")
        _workflows = {}
        return _workflows

    try:
        data = json.loads(WORKFLOWS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Файл должен содержать JSON-объект {name: url}")
        _workflows = {k: v for k, v in data.items() if isinstance(v, str)}
        logger.info(f"n8n: загружено {len(_workflows)} воркфлоу: {list(_workflows.keys())}")
    except Exception as e:
        logger.error(f"Ошибка загрузки n8n_workflows.json: {e}")
        _workflows = {}

    return _workflows


def get_workflows() -> dict[str, str]:
    """Возвращает текущий кэш воркфлоу (без перезагрузки)."""
    return _workflows


def list_workflow_names() -> list[str]:
    return list(_workflows.keys())


async def trigger_workflow(name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """
    Отправляет POST-запрос на вебхук n8n-воркфлоу по имени.
    Возвращает JSON-ответ от n8n или None, если воркфлоу не найден.
    """
    url = _workflows.get(name)
    if not url:
        logger.warning(f"n8n: воркфлоу '{name}' не найден. Доступные: {list_workflow_names()}")
        return None

    return await trigger_url(url, payload, workflow_name=name)


async def trigger_url(
    url: str,
    payload: dict[str, Any],
    workflow_name: str = "unknown",
) -> dict[str, Any]:
    """Отправляет POST-запрос на произвольный URL вебхука n8n."""
    logger.info(f"n8n: вызов воркфлоу '{workflow_name}' → {url}")
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                body = await resp.text()
                try:
                    result = json.loads(body)
                except json.JSONDecodeError:
                    result = {"raw": body}

                result["_http_status"] = resp.status
                logger.info(f"n8n: ответ '{workflow_name}' → HTTP {resp.status}")
                return result
    except aiohttp.ClientError as e:
        logger.error(f"n8n: ошибка запроса к '{workflow_name}': {e}")
        return {"error": str(e), "_http_status": 0}


def build_tools_description() -> str:
    """
    Формирует текстовое описание доступных воркфлоу для вставки в system prompt.
    Используется при перестройке модели Gemini после reload_workflows.
    """
    if not _workflows:
        return ""
    names = "\n".join(f"  - {name}" for name in _workflows)
    return (
        "\n\n---\n"
        "## Доступные n8n-воркфлоу (функция trigger_n8n_workflow)\n"
        "Ты можешь вызывать следующие автоматизации по имени:\n"
        f"{names}\n"
        "Используй их, когда пользователь просит что-то автоматизировать, напомнить, "
        "отправить, записать или выполнить внешнее действие."
    )
