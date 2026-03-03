"""
webhook_server.py — Входящий HTTP-сервер для получения событий от n8n.

Запускается параллельно с Telegram-ботом в том же asyncio event loop.

Эндпоинты:
  GET  /health             — проверка жизни контейнера
  POST /n8n/send           — отправить сообщение пользователю от имени n8n
  POST /n8n/ask            — запустить полный цикл Nataly (как будто написал пользователь)

Аутентификация: Bearer-токен в заголовке Authorization (WEBHOOK_SECRET из .env).
"""

import json
import logging
import os

from aiohttp import web
from aiogram import Bot

logger = logging.getLogger(__name__)

WEBHOOK_PORT = int(os.environ.get("WEBHOOK_PORT", "8080"))
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "")
OWNER_CHAT_ID = int(os.environ.get("OWNER_CHAT_ID", "0"))


# ---------------------------------------------------------------------------
# Auth middleware
# ---------------------------------------------------------------------------

def _check_auth(request: web.Request) -> bool:
    """Проверяет Bearer-токен. Если WEBHOOK_SECRET не задан — пропускает всех."""
    if not WEBHOOK_SECRET:
        return True
    auth = request.headers.get("Authorization", "")
    return auth == f"Bearer {WEBHOOK_SECRET}"


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "service": "nataly"})


async def handle_send(request: web.Request) -> web.Response:
    """
    Принимает сообщение от n8n и пересылает его пользователю в Telegram.

    Body (JSON):
      message   — текст сообщения (обязательно)
      user_id   — Telegram chat_id получателя (опционально, по умолчанию OWNER_CHAT_ID)
      parse_mode — "Markdown" | "HTML" | "" (опционально, по умолчанию Markdown)
    """
    if not _check_auth(request):
        return web.json_response({"error": "Unauthorized"}, status=401)

    try:
        body = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    message = body.get("message", "").strip()
    if not message:
        return web.json_response({"error": "'message' is required"}, status=400)

    chat_id = int(body.get("user_id", OWNER_CHAT_ID))
    if not chat_id:
        return web.json_response({"error": "OWNER_CHAT_ID not configured"}, status=500)

    parse_mode = body.get("parse_mode", "Markdown") or None

    bot: Bot = request.app["bot"]
    try:
        await bot.send_message(chat_id, message, parse_mode=parse_mode)
        logger.info(f"webhook /n8n/send → отправлено в chat {chat_id}")
        return web.json_response({"ok": True})
    except Exception as e:
        logger.error(f"webhook /n8n/send error: {e}")
        return web.json_response({"error": str(e)}, status=500)


async def handle_ask(request: web.Request) -> web.Response:
    """
    Принимает текст от n8n, прогоняет через Nataly (Gemini + RAG),
    отправляет ответ пользователю и возвращает его в HTTP-ответе.

    Body (JSON):
      message  — текст запроса (обязательно)
      user_id  — Telegram chat_id (опционально, по умолчанию OWNER_CHAT_ID)
    """
    if not _check_auth(request):
        return web.json_response({"error": "Unauthorized"}, status=401)

    try:
        body = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    message = body.get("message", "").strip()
    if not message:
        return web.json_response({"error": "'message' is required"}, status=400)

    chat_id = int(body.get("user_id", OWNER_CHAT_ID))
    if not chat_id:
        return web.json_response({"error": "OWNER_CHAT_ID not configured"}, status=500)

    # Импортируем здесь, чтобы избежать циклических зависимостей
    from main import ask_gemini, _split_message

    bot: Bot = request.app["bot"]
    try:
        answer = await ask_gemini(chat_id, message)
        for chunk in _split_message(answer):
            await bot.send_message(chat_id, chunk, parse_mode="Markdown")
        logger.info(f"webhook /n8n/ask → ответ отправлен в chat {chat_id}")
        return web.json_response({"ok": True, "answer": answer})
    except Exception as e:
        logger.error(f"webhook /n8n/ask error: {e}")
        return web.json_response({"error": str(e)}, status=500)


# ---------------------------------------------------------------------------
# Создание и запуск сервера
# ---------------------------------------------------------------------------

async def create_server(bot: Bot) -> web.AppRunner:
    """
    Создаёт aiohttp-приложение и запускает его в фоне.
    Возвращает runner для последующей очистки.
    """
    app = web.Application()
    app["bot"] = bot

    app.router.add_get("/health", handle_health)
    app.router.add_post("/n8n/send", handle_send)
    app.router.add_post("/n8n/ask", handle_ask)

    runner = web.AppRunner(app, access_log=logger)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", WEBHOOK_PORT)
    await site.start()
    logger.info(f"Webhook-сервер запущен на порту {WEBHOOK_PORT}")
    return runner
