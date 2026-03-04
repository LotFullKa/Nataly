"""
llm_client.py — единый модуль для работы с LLM (Gemini, Anthropic Claude).

Публичный API:
- ask_chat(user_id, text) — запрос с сохранением в сессию и память
- generate_text(user_id, prompt) — генерация без побочных эффектов
- init() — инициализация моделей и базы знаний
- available_models() / get_user_model() / set_user_model() — управление моделями
- reset_session(user_id) — сброс сессии
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import google.generativeai as genai
from anthropic import AsyncAnthropic

import llm_config
import memory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Конфигурация (читается при импорте, тяжёлая инициализация — в init())
# ---------------------------------------------------------------------------

GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
ANTHROPIC_API_KEY: str = os.environ.get("ANTHROPIC_API_KEY", "")
SESSION_MAX_TURNS: int = int(os.environ.get("SESSION_MAX_TURNS", "20"))

SOUL_PATH = Path("SOUL.md")

# ---------------------------------------------------------------------------
# Внутреннее состояние (ленивая инициализация через init())
# ---------------------------------------------------------------------------

_gemini_model: genai.GenerativeModel | None = None
_anthropic_client: AsyncAnthropic | None = None

SUPPORTED_MODELS: dict[str, dict[str, Any]] = {}
DEFAULT_MODEL_KEY: str = ""

_user_models: dict[int, str] = {}
_sessions: dict[int, list[dict]] = defaultdict(list)

# ---------------------------------------------------------------------------
# Системная инструкция
# ---------------------------------------------------------------------------


def _load_soul() -> str:
    if not SOUL_PATH.exists():
        logger.warning("SOUL.md не найден, используем пустую системную инструкцию.")
        return ""
    return SOUL_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Инициализация
# ---------------------------------------------------------------------------


def _build_gemini_model() -> genai.GenerativeModel:
    return genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=_load_soul(),
    )


async def init() -> None:
    """Инициализация LLM-клиентов и базы знаний. Вызывать один раз при старте."""
    global _gemini_model, _anthropic_client, SUPPORTED_MODELS, DEFAULT_MODEL_KEY

    logger.info("Инициализация базы знаний...")
    await asyncio.to_thread(memory.load_knowledge_base)

    logger.info("Загрузка конфигурации моделей...")
    SUPPORTED_MODELS = llm_config.get_models()
    DEFAULT_MODEL_KEY = llm_config.get_default_model_key(SUPPORTED_MODELS)

    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)
        _gemini_model = _build_gemini_model()
        logger.info("Gemini модель готова: %s", GEMINI_MODEL)

    if ANTHROPIC_API_KEY:
        _anthropic_client = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
        logger.info("Anthropic клиент готов.")


# ---------------------------------------------------------------------------
# Управление моделями пользователей
# ---------------------------------------------------------------------------


def available_models() -> dict[str, dict[str, Any]]:
    return {
        key: cfg
        for key, cfg in SUPPORTED_MODELS.items()
        if not (cfg.get("provider") == "anthropic" and not ANTHROPIC_API_KEY)
    }


def _default_model_key() -> str:
    models = available_models()
    if DEFAULT_MODEL_KEY in models:
        return DEFAULT_MODEL_KEY
    return next(iter(models), "gemini-flash")


def get_user_model(user_id: int) -> str:
    if user_id not in _user_models:
        _user_models[user_id] = _default_model_key()
    return _user_models[user_id]


def set_user_model(user_id: int, model_key: str) -> None:
    _user_models[user_id] = model_key


def reset_session(user_id: int) -> None:
    _sessions.pop(user_id, None)
    _user_models.pop(user_id, None)


# ---------------------------------------------------------------------------
# Сессионная история и память
# ---------------------------------------------------------------------------


def _append_to_session(user_id: int, user_text: str, answer: str) -> None:
    _sessions[user_id].append({"role": "user", "parts": [user_text]})
    _sessions[user_id].append({"role": "model", "parts": [answer]})

    history = _sessions[user_id]
    if len(history) > SESSION_MAX_TURNS * 2:
        _sessions[user_id] = history[-(SESSION_MAX_TURNS * 2) :]


def _save_turn_to_memory(user_id: int, user_text: str, answer: str) -> None:
    base = str(uuid.uuid4())
    memory.save_dialog_turn(user_id, "user", user_text, f"{base}_u")
    memory.save_dialog_turn(user_id, "model", answer, f"{base}_m")


def _memory_prefix(query: str, user_id: int) -> list[dict]:
    ctx = memory.build_memory_context(query, user_id)
    if not ctx:
        return []
    return [
        {"role": "user", "parts": [ctx]},
        {"role": "model", "parts": ["Понял, учту этот контекст в нашем разговоре."]},
    ]


# ---------------------------------------------------------------------------
# Внутренние функции запросов
# ---------------------------------------------------------------------------


def _safe_gemini_text(response: Any) -> str:
    try:
        return response.text
    except Exception:
        pass
    try:
        parts = response.candidates[0].content.parts
        return " ".join(p.text for p in parts if hasattr(p, "text") and p.text)
    except Exception:
        return ""


async def _ask_gemini(user_id: int, user_text: str) -> str:
    if not _gemini_model:
        return "Gemini не настроен. Проверь GEMINI_API_KEY."

    history = _memory_prefix(user_text, user_id) + _sessions[user_id]
    chat = _gemini_model.start_chat(history=history)

    try:
        response = await asyncio.to_thread(chat.send_message, user_text)
        answer = _safe_gemini_text(response) or (
            "Не получил текстовый ответ от модели. Попробуй перефразировать."
        )
    except Exception as e:
        logger.error("Ошибка Gemini: %s", e)
        answer = "Произошла ошибка при обращении к модели. Попробуй ещё раз."

    return answer


async def _ask_claude(user_id: int, user_text: str) -> str:
    if not _anthropic_client:
        return "Модель Anthropic не настроена. Проверь переменную ANTHROPIC_API_KEY."

    messages: list[dict] = []

    for item in _memory_prefix(user_text, user_id):
        role = "user" if item["role"] == "user" else "assistant"
        messages.append({"role": role, "content": item["parts"][0]})

    for item in _sessions[user_id]:
        role = "user" if item.get("role") == "user" else "assistant"
        text = " ".join(str(p) for p in (item.get("parts") or []))
        if text:
            messages.append({"role": role, "content": text})

    messages.append({"role": "user", "content": user_text})

    model_key = get_user_model(user_id)
    model_cfg = SUPPORTED_MODELS.get(model_key, {})
    model_name = model_cfg.get("model_name", "claude-3-haiku-20240307")

    anthropic_messages = [
        {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
        for m in messages
    ]

    try:
        response = await _anthropic_client.messages.create(
            model=model_name,
            max_tokens=1024,
            system=_load_soul(),
            messages=anthropic_messages,
        )
        chunks = [
            p.text
            for p in (getattr(response, "content", []) or [])
            if getattr(p, "type", None) == "text" and getattr(p, "text", None)
        ]
        answer = "\n".join(chunks).strip() or (
            "Не получил текстовый ответ от модели Anthropic. Попробуй перефразировать."
        )
    except Exception as e:
        logger.error("Ошибка Anthropic: %s", e)
        answer = "Произошла ошибка при обращении к модели Anthropic. Попробуй ещё раз."

    return answer


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------


async def ask_chat(user_id: int, text: str) -> str:
    """
    Основной диалоговый запрос. Сохраняет реплики в сессию и ChromaDB.
    """
    model_key = get_user_model(user_id)
    provider = available_models().get(model_key, {}).get("provider", "gemini")

    if provider == "anthropic":
        answer = await _ask_claude(user_id, text)
    else:
        answer = await _ask_gemini(user_id, text)

    _append_to_session(user_id, text, answer)
    _save_turn_to_memory(user_id, text, answer)
    return answer


async def generate_text(user_id: int, prompt: str) -> str:
    """
    Генерация текста без побочных эффектов (сессия и ChromaDB не изменяются).
    Используется для дневника и прочих фоновых генераций.
    """
    model_key = get_user_model(user_id)
    provider = available_models().get(model_key, {}).get("provider", "gemini")

    try:
        if provider == "anthropic":
            if not _anthropic_client:
                return "Модель Anthropic не настроена. Проверь переменную ANTHROPIC_API_KEY."

            model_cfg = SUPPORTED_MODELS.get(model_key, {})
            model_name = model_cfg.get("model_name", "claude-3-haiku-20240307")

            response = await _anthropic_client.messages.create(
                model=model_name,
                max_tokens=1024,
                system=_load_soul(),
                messages=[
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            )

            parts = getattr(response, "content", []) or []
            chunks: list[str] = []
            for part in parts:
                text = (
                    getattr(part, "text", None)
                    if getattr(part, "type", None) == "text"
                    else None
                )
                if not text and isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text")
                if text:
                    chunks.append(text)
            return "\n".join(chunks).strip()

        if not _gemini_model:
            return "Gemini не настроен. Проверь GEMINI_API_KEY."

        response = await asyncio.to_thread(_gemini_model.generate_content, prompt)
        return _safe_gemini_text(response)

    except Exception as e:
        logger.error("Ошибка LLM при генерации текста: %s", e)
        return ""
