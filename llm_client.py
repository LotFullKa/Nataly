"""
llm_client.py — единый модуль для работы с LLM (Gemini, Anthropic Claude).

Публичный API:
- ask_chat(user_id, text) — запрос с сохранением в сессию и память
- generate_text(user_id, prompt) — генерация без побочных эффектов
- init() — инициализация моделей и базы знаний
- available_models() / get_user_model() / set_user_model() — управление моделями
- reset_session(user_id) — сброс сессии
- get_today_events() / create_task() — прямые обёртки Google-инструментов
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import google.generativeai as genai
from google.generativeai.types import FunctionDeclaration, Tool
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


def _tools_guide() -> str:
    """
    Описание поведения ReAct и доступных инструментов.
    Добавляется к системной инструкции SOUL.md.
    """
    return (
        "У тебя есть доступ к инструментам Python. Используй их в стиле ReAct:\n"
        "- Сначала оцени, хватает ли тебе текущих знаний, чтобы ответить.\n"
        "- Если нужны внешние данные или действия — выбери подходящий инструмент и вызови его.\n"
        "- После получения результата сделай выводы и дай итоговый ответ пользователю.\n"
        "- Не описывай свои внутренние шаги размышлений, отвечай спокойно и по делу.\n\n"
        "Инструменты:\n"
        "- Календарь: get_today_events, get_events_for_date.\n"
        "- Задачи: create_task, list_tasks.\n"
        "- Почта: get_recent_emails (Gmail INBOX).\n"
        "- Контакты: get_contact_info (Google Contacts).\n"
        "- Веб-поиск: web_search (Tavily, актуальный интернет).\n"
        "Выбирай инструменты только тогда, когда они действительно помогают ответить на вопрос.\n"
    )


def _system_instruction() -> str:
    """
    Общая системная инструкция для любых моделей (Gemini, Claude):
    SOUL.md + блок про инструменты и ReAct.
    """
    return f"{_load_soul()}\n\n---\n[TOOLS]\n{_tools_guide()}"


# ---------------------------------------------------------------------------
# Инициализация
# ---------------------------------------------------------------------------


def _build_gemini_model() -> genai.GenerativeModel:
    return genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=_system_instruction(),
        tools=[_google_tools],
    )


# ---------------------------------------------------------------------------
# Google-инструменты (function calling)
# ---------------------------------------------------------------------------

_fn_get_today_events = FunctionDeclaration(
    name="get_today_events",
    description="Получить список событий из Google Calendar на сегодня.",
    parameters={"type": "object", "properties": {}},
)

_fn_get_events_for_date = FunctionDeclaration(
    name="get_events_for_date",
    description="Получить события из Google Calendar на указанную дату.",
    parameters={
        "type": "object",
        "properties": {
            "date": {
                "type": "string",
                "description": "Дата в формате YYYY-MM-DD",
            }
        },
        "required": ["date"],
    },
)

_fn_create_task = FunctionDeclaration(
    name="create_task",
    description="Создать задачу в Google Tasks.",
    parameters={
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Название задачи"},
            "notes": {"type": "string", "description": "Описание / заметки (опционально)"},
            "due_date": {
                "type": "string",
                "description": "Дедлайн в формате YYYY-MM-DD (опционально)",
            },
        },
        "required": ["title"],
    },
)

_fn_list_tasks = FunctionDeclaration(
    name="list_tasks",
    description="Показать текущие задачи из Google Tasks.",
    parameters={"type": "object", "properties": {}},
)

_fn_get_recent_emails = FunctionDeclaration(
    name="get_recent_emails",
    description="Получить дайджест последних писем из Gmail (INBOX).",
    parameters={
        "type": "object",
        "properties": {
            "max_results": {
                "type": "integer",
                "description": "Максимальное количество писем (по умолчанию 10).",
            },
            "query": {
                "type": "string",
                "description": "Gmail search query, например \"is:unread\" (опционально).",
            },
        },
    },
)

_fn_get_contact_info = FunctionDeclaration(
    name="get_contact_info",
    description="Найти контакт в Google Contacts по имени или email.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Имя, фамилия или email контакта.",
            }
        },
        "required": ["query"],
    },
)

_fn_web_search = FunctionDeclaration(
    name="web_search",
    description="Сделать веб-поиск по запросу пользователя через Tavily.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Поисковый запрос.",
            },
            "max_results": {
                "type": "integer",
                "description": "Максимум источников (по умолчанию 5).",
            },
        },
        "required": ["query"],
    },
)

_google_tools = Tool(
    function_declarations=[
        _fn_get_today_events,
        _fn_get_events_for_date,
        _fn_create_task,
        _fn_list_tasks,
        _fn_get_recent_emails,
        _fn_get_contact_info,
        _fn_web_search,
    ]
)


async def _execute_tool(name: str, args: dict[str, Any]) -> str:
    """Выполнить инструмент по имени и вернуть текстовый результат."""
    try:
        from services import (
            google_calendar,
            google_tasks,
            google_gmail,
            google_people,
            tavily_search,
        )

        if name == "get_today_events":
            events = await asyncio.to_thread(
                google_calendar.list_events_for_date, date.today()
            )
            if not events:
                return "На сегодня в календаре ничего нет."
            lines = []
            for e in events:
                t = e.start.strftime("%H:%M") if e.start and not e.all_day else "весь день"
                lines.append(f"• {t}: {e.summary}")
            return "События на сегодня:\n" + "\n".join(lines)

        if name == "get_events_for_date":
            target = date.fromisoformat(args["date"])
            events = await asyncio.to_thread(
                google_calendar.list_events_for_date, target
            )
            if not events:
                return f"На {args['date']} событий нет."
            lines = []
            for e in events:
                t = e.start.strftime("%H:%M") if e.start and not e.all_day else "весь день"
                lines.append(f"• {t}: {e.summary}")
            return f"События на {args['date']}:\n" + "\n".join(lines)

        if name == "create_task":
            due = None
            if args.get("due_date"):
                due = datetime.fromisoformat(args["due_date"])
            task = await asyncio.to_thread(
                google_tasks.add_task,
                title=args["title"],
                notes=args.get("notes"),
                due=due,
            )
            return f"Задача создана: {task.title} (id: {task.id})"

        if name == "list_tasks":
            tasks = await asyncio.to_thread(google_tasks.list_tasks)
            if not tasks:
                return "Список задач пуст."
            lines = [
                f"{'✅' if t.status == 'completed' else '⬜'} {t.title}"
                for t in tasks
            ]
            return "Задачи:\n" + "\n".join(lines)

        if name == "get_recent_emails":
            max_results = int(args.get("max_results", 10) or 10)
            query = args.get("query") or None
            emails = await asyncio.to_thread(
                google_gmail.list_recent_emails,
                max_results,
                query,
            )
            return google_gmail.format_digest(emails)

        if name == "get_contact_info":
            query = str(args.get("query") or "").strip()
            if not query:
                return "Пустой запрос для поиска контакта."
            contacts = await asyncio.to_thread(
                google_people.search_contacts,
                query,
            )
            if not contacts:
                return f"Контакты по запросу \"{query}\" не найдены."
            lines = []
            for c in contacts:
                parts = [c.name or "(без имени)"]
                if c.email:
                    parts.append(f"email: {c.email}")
                if c.phone:
                    parts.append(f"тел: {c.phone}")
                lines.append(" — ".join(parts))
            return "Найдены контакты:\n" + "\n".join(lines)

        if name == "web_search":
            query = str(args.get("query") or "").strip()
            if not query:
                return "Пустой запрос для веб-поиска."
            max_results = int(args.get("max_results", 5) or 5)
            summary = await asyncio.to_thread(
                tavily_search.search_summary,
                query,
                max_results,
            )
            return summary

        return f"Неизвестный инструмент: {name}"

    except Exception as e:
        logger.error("Ошибка при выполнении инструмента %s: %s", name, e)
        return f"Ошибка при выполнении {name}: {e}"


async def get_today_events() -> str:
    """Прямой вызов инструмента (для Telegram-команды /today_events)."""
    return await _execute_tool("get_today_events", {})


async def create_task(title: str, notes: str | None = None, due_date: str | None = None) -> str:
    """Прямой вызов инструмента (для Telegram-команды /add_task)."""
    args: dict[str, Any] = {"title": title}
    if notes:
        args["notes"] = notes
    if due_date:
        args["due_date"] = due_date
    return await _execute_tool("create_task", args)


async def get_recent_emails(max_results: int = 10, query: str | None = None) -> str:
    """Прямой вызов Gmail-дайджеста (для Telegram-команды /mail_digest)."""
    args: dict[str, Any] = {"max_results": max_results}
    if query:
        args["query"] = query
    return await _execute_tool("get_recent_emails", args)


async def get_contact_info(query: str) -> str:
    """Прямой вызов поиска контакта (для Telegram-команды /whois)."""
    return await _execute_tool("get_contact_info", {"query": query})


async def web_search(query: str, max_results: int = 5) -> str:
    """Прямой вызов веб-поиска (для Telegram-команды /web)."""
    args: dict[str, Any] = {"query": query, "max_results": max_results}
    return await _execute_tool("web_search", args)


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

        # Function calling loop: если модель вызвала инструмент — выполняем и отправляем результат
        max_rounds = 5
        for _ in range(max_rounds):
            fc = response.candidates[0].content.parts[0]
            if not hasattr(fc, "function_call") or not fc.function_call.name:
                break

            fn_name = fc.function_call.name
            fn_args = dict(fc.function_call.args) if fc.function_call.args else {}
            logger.info("Gemini вызвал инструмент: %s(%s)", fn_name, fn_args)

            tool_result = await _execute_tool(fn_name, fn_args)

            from google.protobuf.struct_pb2 import Struct
            result_struct = Struct()
            result_struct.update({"result": tool_result})

            response = await asyncio.to_thread(
                chat.send_message,
                genai.protos.Part(
                    function_response=genai.protos.FunctionResponse(
                        name=fn_name,
                        response=result_struct,
                    )
                ),
            )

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

    # Собираем историю так же, как раньше
    base_messages: list[dict] = []
    for item in _memory_prefix(user_text, user_id):
        role = "user" if item["role"] == "user" else "assistant"
        base_messages.append(
            {"role": role, "content": [{"type": "text", "text": item["parts"][0]}]}
        )

    for item in _sessions[user_id]:
        role = "user" if item.get("role") == "user" else "assistant"
        text = " ".join(str(p) for p in (item.get("parts") or []))
        if text:
            base_messages.append(
                {"role": role, "content": [{"type": "text", "text": text}]}
            )

    base_messages.append(
        {"role": "user", "content": [{"type": "text", "text": user_text}]}
    )

    model_key = get_user_model(user_id)
    model_cfg = SUPPORTED_MODELS.get(model_key, {})
    model_name = model_cfg.get("model_name", "claude-3-haiku-20240307")

    # Описания инструментов для Anthropic (аналог _google_tools)
    anthropic_tools = [
        {
            "name": "get_today_events",
            "description": "Получить список событий из Google Calendar на сегодня.",
            "input_schema": {"type": "object", "properties": {}},
        },
        {
            "name": "get_events_for_date",
            "description": "Получить события из Google Calendar на указанную дату.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Дата в формате YYYY-MM-DD",
                    }
                },
                "required": ["date"],
            },
        },
        {
            "name": "create_task",
            "description": "Создать задачу в Google Tasks.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Название задачи",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Описание / заметки (опционально)",
                    },
                    "due_date": {
                        "type": "string",
                        "description": "Дедлайн в формате YYYY-MM-DD (опционально)",
                    },
                },
                "required": ["title"],
            },
        },
        {
            "name": "list_tasks",
            "description": "Показать текущие задачи из Google Tasks.",
            "input_schema": {"type": "object", "properties": {}},
        },
        {
            "name": "get_recent_emails",
            "description": "Получить дайджест последних писем из Gmail (INBOX).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "max_results": {
                        "type": "integer",
                        "description": "Максимальное количество писем (по умолчанию 10).",
                    },
                    "query": {
                        "type": "string",
                        "description": 'Gmail search query, например "is:unread" (опционально).',
                    },
                },
            },
        },
        {
            "name": "get_contact_info",
            "description": "Найти контакт в Google Contacts по имени или email.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Имя, фамилия или email контакта.",
                    }
                },
                "required": ["query"],
            },
        },
        {
            "name": "web_search",
            "description": "Сделать веб-поиск по запросу пользователя через Tavily.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Поисковый запрос.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Максимум источников (по умолчанию 5).",
                    },
                },
                "required": ["query"],
            },
        },
    ]

    messages = base_messages

    try:
        max_rounds = 5
        for _ in range(max_rounds):
            response = await _anthropic_client.messages.create(
                model=model_name,
                max_tokens=1024,
                system=_system_instruction(),
                tools=anthropic_tools,
                tool_choice="auto",
                messages=messages,
            )

            content_blocks = getattr(response, "content", []) or []

            # Добавляем ответ ассистента в историю
            messages.append({"role": "assistant", "content": content_blocks})

            # Ищем tool_use-блоки
            tool_uses = []
            for block in content_blocks:
                block_type = getattr(block, "type", None) or (
                    isinstance(block, dict) and block.get("type")
                )
                if block_type == "tool_use":
                    tool_uses.append(block)

            if not tool_uses:
                # Нет вызовов инструментов — извлекаем текстовый ответ
                chunks: list[str] = []
                for b in content_blocks:
                    b_type = getattr(b, "type", None) or (
                        isinstance(b, dict) and b.get("type")
                    )
                    if b_type == "text":
                        text = getattr(b, "text", None) or (
                            isinstance(b, dict) and b.get("text")
                        )
                        if text:
                            chunks.append(text)
                answer = "\n".join(chunks).strip() or (
                    "Не получил текстовый ответ от модели Anthropic. Попробуй перефразировать."
                )
                return answer

            # Обрабатываем tool_use и добавляем результаты как tool_result
            for tu in tool_uses:
                name = getattr(tu, "name", None) or (
                    isinstance(tu, dict) and tu.get("name")
                )
                tool_id = getattr(tu, "id", None) or (
                    isinstance(tu, dict) and tu.get("id")
                )
                tool_input = getattr(tu, "input", None) or (
                    isinstance(tu, dict) and tu.get("input")
                ) or {}

                logger.info("Claude вызвал инструмент: %s(%s)", name, tool_input)
                result_text = await _execute_tool(str(name), dict(tool_input))

                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_id,
                                "content": result_text,
                            }
                        ],
                    }
                )

        # Если вышли из цикла по лимиту — возвращаем последнее, что удалось собрать
        return "Не удалось завершить цепочку инструментов Claude за разумное число шагов."

    except Exception as e:
        logger.error("Ошибка Anthropic: %s", e)
        return "Произошла ошибка при обращении к модели Anthropic. Попробуй ещё раз."


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------


async def ask_chat(user_id: int, text: str) -> str:
    """
    Основной диалоговый запрос (только текст).
    Сохраняет реплики в сессию и ChromaDB.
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


async def ask(
    user_id: int,
    text: str | None = None,
    images: list[bytes] | None = None,
    audio_bytes: bytes | None = None,
    audio_mime: str = "audio/ogg",
) -> str:
    """
    Единый мультимодальный вход. Собирает все модальности в один запрос к Gemini.
    Для Anthropic — fallback на текст (описание изображений/аудио через Gemini).
    """
    model_key = get_user_model(user_id)
    provider = available_models().get(model_key, {}).get("provider", "gemini")

    # Для Anthropic пока поддерживаем только текст; если есть медиа — используем Gemini
    if provider == "anthropic" and not images and not audio_bytes:
        return await ask_chat(user_id, text or "")

    if not _gemini_model:
        return "Gemini не настроен. Проверь GEMINI_API_KEY."

    parts: list[Any] = []

    if images:
        for img_data in images:
            parts.append({"mime_type": "image/jpeg", "data": img_data})

    if audio_bytes:
        parts.append({"mime_type": audio_mime, "data": audio_bytes})

    if text:
        parts.append(text)
    elif not parts:
        return "Пустое сообщение — нечего обрабатывать."

    if not text and images and not audio_bytes:
        parts.append("Опиши, что на этом изображении. Если есть текст — приведи его.")
    elif not text and audio_bytes and not images:
        parts.append("Расшифруй эту аудиозапись и ответь на содержание.")

    history = _memory_prefix(text or "", user_id) + _sessions[user_id]
    chat = _gemini_model.start_chat(history=history)

    try:
        response = await asyncio.to_thread(chat.send_message, parts)

        max_rounds = 5
        for _ in range(max_rounds):
            fc = response.candidates[0].content.parts[0]
            if not hasattr(fc, "function_call") or not fc.function_call.name:
                break
            fn_name = fc.function_call.name
            fn_args = dict(fc.function_call.args) if fc.function_call.args else {}
            logger.info("Gemini вызвал инструмент: %s(%s)", fn_name, fn_args)
            tool_result = await _execute_tool(fn_name, fn_args)
            from google.protobuf.struct_pb2 import Struct
            result_struct = Struct()
            result_struct.update({"result": tool_result})
            response = await asyncio.to_thread(
                chat.send_message,
                genai.protos.Part(
                    function_response=genai.protos.FunctionResponse(
                        name=fn_name, response=result_struct,
                    )
                ),
            )

        answer = _safe_gemini_text(response) or (
            "Не получил текстовый ответ от модели. Попробуй перефразировать."
        )
    except Exception as e:
        logger.error("Ошибка Gemini (мультимодальный): %s", e)
        answer = "Произошла ошибка при обращении к модели. Попробуй ещё раз."

    user_summary = text or "[медиа-сообщение]"
    _append_to_session(user_id, user_summary, answer)
    _save_turn_to_memory(user_id, user_summary, answer)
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
                system=_system_instruction(),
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
