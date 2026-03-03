"""
main.py — Telegram-бот Nataly на базе aiogram 3.x и Google Gemini API.

Архитектура запроса:
1. Получаем сообщение пользователя
2. Ищем релевантный контекст в ChromaDB (memory.py)
3. Формируем промпт: [MEMORY блок] + история сессии + новое сообщение
4. Отправляем в Gemini с system_instruction из SOUL.md + инструменты n8n
5. Если Gemini вызывает функцию trigger_n8n_workflow — выполняем, возвращаем результат
6. Сохраняем реплику в ChromaDB и возвращаем ответ
"""

import asyncio
import json
import logging
import os
import uuid
from collections import defaultdict
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart, Command
from aiogram.types import Message
from aiogram.enums import ParseMode
from aiogram.client.default import DefaultBotProperties
import google.generativeai as genai
from dotenv import load_dotenv

import memory
import n8n
import webhook_server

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
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
SESSION_MAX_TURNS = int(os.environ.get("SESSION_MAX_TURNS", "20"))

SOUL_PATH = Path("SOUL.md")

# ---------------------------------------------------------------------------
# Загрузка системной инструкции
# ---------------------------------------------------------------------------

def load_soul() -> str:
    if not SOUL_PATH.exists():
        logger.warning("SOUL.md не найден, используем пустую системную инструкцию.")
        return ""
    return SOUL_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Gemini — модель и инструменты n8n
# ---------------------------------------------------------------------------

genai.configure(api_key=GEMINI_API_KEY)

# Определение функции trigger_n8n_workflow для Gemini function calling.
# Описание динамически обновляется при перезагрузке воркфлоу.
_N8N_FUNCTION_DECL = genai.protos.FunctionDeclaration(
    name="trigger_n8n_workflow",
    description=(
        "Запускает n8n-автоматизацию по имени. Используй, когда пользователь просит "
        "что-то автоматизировать: напомнить, отправить письмо, создать задачу, "
        "записать в Notion, добавить в календарь и т.п. "
        "Список доступных воркфлоу смотри в системной инструкции."
    ),
    parameters=genai.protos.Schema(
        type=genai.protos.Type.OBJECT,
        properties={
            "workflow_name": genai.protos.Schema(
                type=genai.protos.Type.STRING,
                description="Имя воркфлоу из конфига (например: 'send_email', 'create_reminder')",
            ),
            "payload": genai.protos.Schema(
                type=genai.protos.Type.STRING,
                description="Данные для воркфлоу в виде JSON-строки (например: '{\"text\": \"купить молоко\", \"time\": \"18:00\"}')",
            ),
        },
        required=["workflow_name"],
    ),
)

_N8N_TOOL = genai.protos.Tool(function_declarations=[_N8N_FUNCTION_DECL])

# Глобальный экземпляр модели. Пересоздаётся при reload_workflows, чтобы
# обновить описание доступных воркфлоу в системной инструкции.
_gemini_model: genai.GenerativeModel = None  # type: ignore[assignment]


def _build_model() -> genai.GenerativeModel:
    soul = load_soul()
    system_instruction = soul + n8n.build_tools_description()
    workflows = n8n.get_workflows()
    tools = [_N8N_TOOL] if workflows else []
    return genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system_instruction,
        tools=tools or None,
    )


# ---------------------------------------------------------------------------
# Сессионная история (in-memory, на пользователя)
# ---------------------------------------------------------------------------

# {user_id: [{"role": "user"|"model", "parts": [str]}, ...]}
_sessions: dict[int, list[dict]] = defaultdict(list)


def _trim_session(user_id: int) -> None:
    history = _sessions[user_id]
    if len(history) > SESSION_MAX_TURNS * 2:
        _sessions[user_id] = history[-(SESSION_MAX_TURNS * 2):]


# ---------------------------------------------------------------------------
# Gemini: function calling helpers
# ---------------------------------------------------------------------------

def _extract_function_call(response) -> tuple[str, dict] | None:
    """Извлекает первый function_call из ответа Gemini, если есть."""
    try:
        for part in response.candidates[0].content.parts:
            if hasattr(part, "function_call") and part.function_call.name:
                fc = part.function_call
                return fc.name, dict(fc.args)
    except (IndexError, AttributeError):
        pass
    return None


def _safe_text(response) -> str:
    """Извлекает текст из ответа Gemini, обходя блокировки safety."""
    try:
        return response.text
    except Exception:
        pass
    try:
        parts = response.candidates[0].content.parts
        return " ".join(p.text for p in parts if hasattr(p, "text") and p.text)
    except Exception:
        return ""


async def _execute_gemini_function(fn_name: str, args: dict) -> str:
    """Выполняет функцию, запрошенную Gemini, и возвращает строку-результат."""
    if fn_name == "trigger_n8n_workflow":
        workflow_name = args.get("workflow_name", "")
        payload_raw = args.get("payload", "{}")

        try:
            payload = json.loads(payload_raw) if isinstance(payload_raw, str) else payload_raw
        except json.JSONDecodeError:
            payload = {"data": payload_raw}

        result = await n8n.trigger_workflow(workflow_name, payload)
        if result is None:
            available = n8n.list_workflow_names()
            return json.dumps(
                {"error": f"Workflow '{workflow_name}' не найден.", "available": available},
                ensure_ascii=False,
            )
        return json.dumps(result, ensure_ascii=False, default=str)

    return json.dumps({"error": f"Неизвестная функция: {fn_name}"})


async def _run_gemini_chat(chat, user_text: str) -> str:
    """
    Отправляет сообщение и обрабатывает цикл function calling.
    Возвращает финальный текстовый ответ.
    """
    response = await asyncio.to_thread(chat.send_message, user_text)

    # Цикл: Gemini может вызывать несколько функций подряд
    for _ in range(5):
        fc = _extract_function_call(response)
        if fc is None:
            break

        fn_name, fn_args = fc
        logger.info(f"Gemini вызывает функцию: {fn_name}({fn_args})")

        fn_result = await _execute_gemini_function(fn_name, fn_args)
        logger.info(f"Результат функции {fn_name}: {fn_result[:200]}")

        # Отправляем результат обратно в Gemini
        response = await asyncio.to_thread(
            chat.send_message,
            genai.protos.Content(
                parts=[
                    genai.protos.Part(
                        function_response=genai.protos.FunctionResponse(
                            name=fn_name,
                            response={"result": fn_result},
                        )
                    )
                ]
            ),
        )

    return _safe_text(response)


# ---------------------------------------------------------------------------
# Основная функция запроса к Gemini
# ---------------------------------------------------------------------------

async def ask_gemini(user_id: int, user_text: str) -> str:
    """
    Строит промпт с контекстом памяти и отправляет в Gemini.
    Возвращает текстовый ответ (после возможных function calls).
    """
    memory_context = memory.build_memory_context(user_text, user_id)

    extra_history: list[dict] = []
    if memory_context:
        extra_history = [
            {"role": "user", "parts": [memory_context]},
            {"role": "model", "parts": ["Понял, учту этот контекст в нашем разговоре."]},
        ]

    full_history = extra_history + _sessions[user_id]
    chat = _gemini_model.start_chat(history=full_history)

    try:
        answer = await _run_gemini_chat(chat, user_text)
        if not answer:
            answer = "Не получил текстовый ответ от модели. Попробуй перефразировать."
    except Exception as e:
        logger.error(f"Ошибка Gemini: {e}")
        answer = "Произошла ошибка при обращении к модели. Попробуй ещё раз."

    _sessions[user_id].append({"role": "user", "parts": [user_text]})
    _sessions[user_id].append({"role": "model", "parts": [answer]})
    _trim_session(user_id)

    turn_base = str(uuid.uuid4())
    memory.save_dialog_turn(user_id, "user", user_text, f"{turn_base}_u")
    memory.save_dialog_turn(user_id, "model", answer, f"{turn_base}_m")

    return answer


# ---------------------------------------------------------------------------
# Aiogram: бот и хэндлеры
# ---------------------------------------------------------------------------

bot = Bot(
    token=TELEGRAM_TOKEN,
    default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    name = message.from_user.first_name or "друг"
    workflows = n8n.list_workflow_names()
    n8n_hint = (
        f"\n\nПодключено n8n-воркфлоу: {', '.join(f'`{w}`' for w in workflows)}"
        if workflows
        else ""
    )
    await message.answer(
        f"Привет, {name}. Я Nataly — твой персональный ассистент.\n"
        f"Просто напиши мне что-нибудь.{n8n_hint}"
    )


@dp.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    _sessions.pop(message.from_user.id, None)
    await message.answer("История сессии очищена. Начинаем с чистого листа.")


@dp.message(Command("reload_knowledge"))
async def cmd_reload_knowledge(message: Message) -> None:
    await message.answer("Загружаю базу знаний...")
    added = await asyncio.to_thread(memory.load_knowledge_base)
    await message.answer(f"Готово. Добавлено новых фрагментов: {added}.")


@dp.message(Command("reload_workflows"))
async def cmd_reload_workflows(message: Message) -> None:
    """Перезагрузка n8n_workflows.json и пересборка модели Gemini."""
    global _gemini_model
    await message.answer("Перезагружаю список n8n-воркфлоу...")
    n8n.load_workflows()
    _gemini_model = _build_model()
    names = n8n.list_workflow_names()
    if names:
        await message.answer(
            f"Готово. Загружено воркфлоу ({len(names)}):\n" +
            "\n".join(f"• `{name}`" for name in names)
        )
    else:
        await message.answer("Воркфлоу не найдены. Проверь `n8n_workflows.json`.")


@dp.message(Command("workflows"))
async def cmd_workflows(message: Message) -> None:
    """Показать список доступных n8n-воркфлоу."""
    names = n8n.list_workflow_names()
    if not names:
        await message.answer(
            "Нет подключённых воркфлоу.\n"
            "Создай `n8n_workflows.json` по образцу `n8n_workflows.json.example`."
        )
        return
    await message.answer(
        f"*Доступные n8n-воркфлоу* ({len(names)}):\n" +
        "\n".join(f"• `{name}`" for name in names)
    )


@dp.message(Command("workflow"))
async def cmd_workflow(message: Message) -> None:
    """
    Вручную запустить воркфлоу: /workflow <name> [json_payload]
    Пример: /workflow send_email {"to": "me@example.com", "text": "Привет!"}
    """
    parts = (message.text or "").split(maxsplit=2)
    if len(parts) < 2:
        await message.answer("Использование: `/workflow <name> [json_payload]`")
        return

    name = parts[1]
    payload: dict = {}
    if len(parts) == 3:
        try:
            payload = json.loads(parts[2])
        except json.JSONDecodeError:
            payload = {"data": parts[2]}

    await message.answer(f"Запускаю воркфлоу `{name}`...")
    result = await n8n.trigger_workflow(name, payload)
    if result is None:
        available = n8n.list_workflow_names()
        hint = f"\nДоступные: {', '.join(f'`{w}`' for w in available)}" if available else ""
        await message.answer(f"Воркфлоу `{name}` не найден.{hint}")
    else:
        status = result.pop("_http_status", "?")
        body = json.dumps(result, ensure_ascii=False, indent=2)
        await message.answer(f"HTTP {status}\n```json\n{body[:1500]}\n```")


@dp.message(F.text)
async def handle_message(message: Message) -> None:
    user_id = message.from_user.id
    user_text = message.text.strip()

    if not user_text:
        return

    await bot.send_chat_action(message.chat.id, "typing")
    answer = await ask_gemini(user_id, user_text)

    for chunk in _split_message(answer):
        await message.answer(chunk)


def _split_message(text: str, max_len: int = 4000) -> list[str]:
    if len(text) <= max_len:
        return [text]
    parts = []
    while text:
        parts.append(text[:max_len])
        text = text[max_len:]
    return parts


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

async def main() -> None:
    global _gemini_model

    logger.info("Инициализация базы знаний...")
    await asyncio.to_thread(memory.load_knowledge_base)

    logger.info("Загрузка n8n-воркфлоу...")
    n8n.load_workflows()

    logger.info("Сборка модели Gemini...")
    _gemini_model = _build_model()

    logger.info("Запуск webhook-сервера...")
    runner = await webhook_server.create_server(bot)

    logger.info(f"Запуск бота (модель: {GEMINI_MODEL})...")
    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
