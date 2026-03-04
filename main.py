"""
main.py — Telegram-бот Nataly (aiogram 3.x, Google Gemini, Anthropic Claude).

Поток обработки сообщения:
1. Получаем текст пользователя
2. Извлекаем релевантный контекст из ChromaDB (memory.py)
3. Формируем промпт: [MEMORY] + история сессии + новое сообщение
4. Отправляем в выбранный LLM (system_instruction из SOUL.md)
5. Сохраняем реплику в сессию и ChromaDB, возвращаем ответ
"""

import asyncio
import logging
import os
import uuid
from collections import defaultdict
from pathlib import Path

import google.generativeai as genai
from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from anthropic import AsyncAnthropic
from dotenv import load_dotenv

import journal
import llm_config
import memory

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
SESSION_MAX_TURNS = int(os.environ.get("SESSION_MAX_TURNS", "20"))

SOUL_PATH = Path("SOUL.md")

# ---------------------------------------------------------------------------
# Системная инструкция
# ---------------------------------------------------------------------------


def load_soul() -> str:
    if not SOUL_PATH.exists():
        logger.warning("SOUL.md не найден, используем пустую системную инструкцию.")
        return ""
    return SOUL_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# LLM-клиенты
# ---------------------------------------------------------------------------

genai.configure(api_key=GEMINI_API_KEY)

_anthropic_client: AsyncAnthropic | None = (
    AsyncAnthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None
)

SUPPORTED_MODELS: dict[str, dict] = llm_config.get_models()
DEFAULT_MODEL_KEY: str = llm_config.get_default_model_key(SUPPORTED_MODELS)


def _build_gemini_model() -> genai.GenerativeModel:
    return genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=load_soul(),
    )


_gemini_model: genai.GenerativeModel = _build_gemini_model()

# ---------------------------------------------------------------------------
# Управление моделями
# ---------------------------------------------------------------------------

_user_models: dict[int, str] = {}


def _available_models() -> dict[str, dict]:
    return {
        key: cfg
        for key, cfg in SUPPORTED_MODELS.items()
        if not (cfg.get("provider") == "anthropic" and not ANTHROPIC_API_KEY)
    }


def _default_model_key() -> str:
    models = _available_models()
    if DEFAULT_MODEL_KEY in models:
        return DEFAULT_MODEL_KEY
    return next(iter(models), "gemini-flash")


def _get_user_model(user_id: int) -> str:
    if user_id not in _user_models:
        _user_models[user_id] = _default_model_key()
    return _user_models[user_id]


# ---------------------------------------------------------------------------
# Сессионная история
# ---------------------------------------------------------------------------

_sessions: dict[int, list[dict]] = defaultdict(list)


def _append_to_session(user_id: int, user_text: str, answer: str) -> None:
    _sessions[user_id].append({"role": "user", "parts": [user_text]})
    _sessions[user_id].append({"role": "model", "parts": [answer]})

    history = _sessions[user_id]
    if len(history) > SESSION_MAX_TURNS * 2:
        _sessions[user_id] = history[-(SESSION_MAX_TURNS * 2):]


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
# Запросы к LLM
# ---------------------------------------------------------------------------


def _safe_gemini_text(response) -> str:
    try:
        return response.text
    except Exception:
        pass
    try:
        parts = response.candidates[0].content.parts
        return " ".join(p.text for p in parts if hasattr(p, "text") and p.text)
    except Exception:
        return ""


async def ask_gemini(user_id: int, user_text: str) -> str:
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

    _append_to_session(user_id, user_text, answer)
    _save_turn_to_memory(user_id, user_text, answer)
    return answer


async def ask_claude(user_id: int, user_text: str) -> str:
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

    anthropic_messages = [
        {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
        for m in messages
    ]

    model_name = SUPPORTED_MODELS["claude-haiku"]["model_name"]

    try:
        response = await _anthropic_client.messages.create(
            model=model_name,
            max_tokens=1024,
            system=load_soul(),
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

    _append_to_session(user_id, user_text, answer)
    _save_turn_to_memory(user_id, user_text, answer)
    return answer


async def ask_chat_model(user_id: int, user_text: str) -> str:
    """
    Единая точка входа для чат-запросов.
    Выбор конкретного бэкенда делается по текущей модели пользователя.
    """
    model_key = _get_user_model(user_id)
    provider = _available_models().get(model_key, {}).get("provider", "gemini")

    if provider == "anthropic":
        return await ask_claude(user_id, user_text)
    return await ask_gemini(user_id, user_text)


async def generate_with_current_model(user_id: int, prompt: str) -> str:
    """
    Генерация текста текущей моделью без побочных эффектов:
    история сессии и ChromaDB не изменяются.
    """
    model_key = _get_user_model(user_id)
    provider = _available_models().get(model_key, {}).get("provider", "gemini")

    try:
        if provider == "anthropic":
            if not _anthropic_client:
                return (
                    "Модель Anthropic не настроена. "
                    "Проверь переменную ANTHROPIC_API_KEY."
                )

            model_name = SUPPORTED_MODELS["claude-haiku"]["model_name"]
            response = await _anthropic_client.messages.create(
                model=model_name,
                max_tokens=1024,
                system=load_soul(),
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}],
                    }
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

        # По умолчанию — Gemini
        response = await asyncio.to_thread(_gemini_model.generate_content, prompt)
        return _safe_gemini_text(response)

    except Exception as e:
        logger.error("Ошибка LLM при генерации текста: %s", e)
        return ""


# ---------------------------------------------------------------------------
# Генерация дневника
# ---------------------------------------------------------------------------


async def generate_daily_journal(
    user_id: int, target_date: str | None = None
) -> tuple[str, str]:
    date_str, timeline = journal.build_daily_timeline(user_id, target_date)

    if not timeline:
        content = f"За {date_str} не было заметного диалога."
        journal.write_journal_file(date_str, content)
        return date_str, content

    prompt = journal.build_journal_prompt(date_str, timeline)
    content = await generate_with_current_model(user_id, prompt)
    if not content:
        content = f"За {date_str} не удалось собрать содержательную запись."

    journal.write_journal_file(date_str, content)
    return date_str, content


# ---------------------------------------------------------------------------
# Telegram-бот
# ---------------------------------------------------------------------------

bot = Bot(
    token=TELEGRAM_TOKEN,
    default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    name = message.from_user.first_name or "друг"
    await message.answer(
        f"Привет, {name}. Я Nataly — твой персональный ассистент.\n"
        "Просто напиши мне что-нибудь."
    )


@dp.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    user_id = message.from_user.id
    _sessions.pop(user_id, None)
    _user_models.pop(user_id, None)
    await message.answer("История сессии очищена. Начинаем с чистого листа.")


@dp.message(Command("reload_knowledge"))
async def cmd_reload_knowledge(message: Message) -> None:
    await message.answer("Загружаю базу знаний...")
    added = await asyncio.to_thread(memory.load_knowledge_base)
    await message.answer(f"Готово. Добавлено новых фрагментов: {added}.")


@dp.message(Command("journal_today"))
async def cmd_journal_today(message: Message) -> None:
    await message.answer("Собираю дневник за сегодня...")
    date_str, content = await generate_daily_journal(message.from_user.id)
    await message.answer(f"Дневник за {date_str} сохранён в Obsidian.\n\n{content[:1500]}")


@dp.message(Command("model"))
async def cmd_model(message: Message) -> None:
    """
    /model          — список доступных моделей
    /model <ключ>   — переключить модель
    """
    user_id = message.from_user.id
    parts = (message.text or "").split(maxsplit=1)
    models = _available_models()
    current = _get_user_model(user_id)

    if len(parts) == 1:
        if not models:
            await message.answer("Доступных моделей нет. Проверь настройки API-ключей.")
            return
        lines = ["*Доступные модели:*"]
        for key, cfg in models.items():
            mark = " (текущая)" if key == current else ""
            lines.append(f"- `{key}` — {cfg.get('title', '')}{mark}")
        lines.append("\nЧтобы выбрать модель, напиши `/model <ключ>`.")
        await message.answer("\n".join(lines))
        return

    requested = parts[1].strip()
    if requested not in models:
        keys = ", ".join(f"`{k}`" for k in models)
        await message.answer(f"Неизвестный ключ модели.\nДоступные: {keys}")
        return

    _user_models[user_id] = requested
    title = models[requested].get("title", requested)
    await message.answer(f"Модель переключена на `{requested}` ({title}).")


@dp.message(F.text)
async def handle_message(message: Message) -> None:
    user_id = message.from_user.id
    user_text = message.text.strip()
    if not user_text:
        return

    await bot.send_chat_action(message.chat.id, "typing")

    answer = await ask_chat_model(user_id, user_text)

    for chunk in _split_message(answer):
        await message.answer(chunk)


def _split_message(text: str, max_len: int = 4000) -> list[str]:
    if len(text) <= max_len:
        return [text]
    return [text[i : i + max_len] for i in range(0, len(text), max_len)]


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------


async def main() -> None:
    global _gemini_model

    logger.info("Инициализация базы знаний...")
    await asyncio.to_thread(memory.load_knowledge_base)

    logger.info("Сборка модели Gemini...")
    _gemini_model = _build_gemini_model()

    logger.info("Запуск бота (модель: %s)...", GEMINI_MODEL)
    await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


if __name__ == "__main__":
    asyncio.run(main())
