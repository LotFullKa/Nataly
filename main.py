"""
main.py — Telegram-бот Nataly (aiogram 3.x).

Тонкий входной слой: хэндлеры команд, маршрутизация сообщений,
запуск polling. Вся LLM-логика — в llm_client.py.
"""

import asyncio
import io
import logging
import os

from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, Message
from dotenv import load_dotenv

import health
import journal
import llm_client
import memory
import bot_menu

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]

bot = Bot(
    token=TELEGRAM_TOKEN,
    default=DefaultBotProperties(parse_mode=ParseMode.MARKDOWN),
)
dp = Dispatcher()


# ---------------------------------------------------------------------------
# Команды
# ---------------------------------------------------------------------------


def _current_model_line(user_id: int) -> str:
    models = llm_client.available_models()
    if not models:
        return "Сейчас модели LLM не настроены. Проверь конфигурацию и API-ключи."

    key = llm_client.get_user_model(user_id)
    cfg = models.get(key, {})
    title = cfg.get("title", "") or key
    return f"Сейчас будет отвечать модель: `{key}` — {title}"


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    name = message.from_user.first_name or "друг"
    await message.answer(
        f"Привет, {name}. Я Nataly — твой персональный ассистент.\n"
        "Просто напиши мне что-нибудь."
    )


@dp.message(Command("menu"))
async def cmd_menu(message: Message) -> None:
    user_id = message.from_user.id
    text = (
        "Главное меню Nataly.\n"
        f"{_current_model_line(user_id)}\n\n"
        "Выбери раздел:"
    )
    await message.answer(text, reply_markup=bot_menu.build_main_menu())


@dp.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    llm_client.reset_session(message.from_user.id)
    await message.answer("История сессии очищена. Начинаем с чистого листа.")


@dp.message(Command("reload_knowledge"))
async def cmd_reload_knowledge(message: Message) -> None:
    await message.answer("Загружаю базу знаний...")
    added = await asyncio.to_thread(memory.load_knowledge_base)
    await message.answer(f"Готово. Добавлено новых фрагментов: {added}.")


@dp.message(Command("journal_today"))
async def cmd_journal_today(message: Message) -> None:
    await message.answer("Собираю дневник за сегодня...")
    date_str, content = await journal.generate_daily_journal(message.from_user.id)
    await message.answer(
        f"Дневник за {date_str} сохранён в Obsidian.\n\n{content[:1500]}"
    )


@dp.message(Command("model"))
async def cmd_model(message: Message) -> None:
    user_id = message.from_user.id
    parts = (message.text or "").split(maxsplit=1)
    models = llm_client.available_models()
    current = llm_client.get_user_model(user_id)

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

    llm_client.set_user_model(user_id, requested)
    title = models[requested].get("title", requested)
    await message.answer(f"Модель переключена на `{requested}` ({title}).")


@dp.message(Command("today_events"))
async def cmd_today_events(message: Message) -> None:
    await message.answer("Загружаю события на сегодня...")
    result = await llm_client.get_today_events()
    await message.answer(result)


@dp.message(Command("add_task"))
async def cmd_add_task(message: Message) -> None:
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        await message.answer("Использование: `/add_task Название задачи`")
        return
    title = parts[1].strip()
    result = await llm_client.create_task(title)
    await message.answer(result)


@dp.message(Command("mail_digest"))
async def cmd_mail_digest(message: Message) -> None:
    await message.answer("Собираю дайджест последних писем...")
    result = await llm_client.get_recent_emails()
    await message.answer(result)


@dp.message(Command("whois"))
async def cmd_whois(message: Message) -> None:
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        await message.answer("Использование: `/whois Имя_или_email`")
        return
    query = parts[1].strip()
    result = await llm_client.get_contact_info(query)
    await message.answer(result)


@dp.message(Command("web"))
async def cmd_web(message: Message) -> None:
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        await message.answer("Использование: `/web запрос в интернет`")
        return
    query = parts[1].strip()
    await message.answer("Ищу в интернете через Tavily...")
    result = await llm_client.web_search(query)
    await message.answer(result)


@dp.callback_query(F.data.startswith("model:set:"))
async def cb_model_set(callback: CallbackQuery) -> None:
    user_id = callback.from_user.id
    data = callback.data or ""
    parts = data.split(":", maxsplit=2)
    if len(parts) != 3:
        await callback.answer("Некорректный выбор модели.")
        return

    model_key = parts[2]
    models = llm_client.available_models()

    if model_key not in models:
        await callback.answer("Эта модель сейчас недоступна. Обновляю список моделей.")
        current_key = llm_client.get_user_model(user_id)
        if not models:
            await callback.message.edit_text(
                "Модели LLM сейчас не настроены. Проверь конфигурацию и API-ключи."
            )
            return
        cfg = models.get(current_key, {})
        title = cfg.get("title", "") or current_key
        text = (
            "Подменю моделей LLM.\n"
            f"Сейчас активна: `{current_key}` — {title}\n\n"
            "Выбери модель из списка:"
        )
        kb = bot_menu.build_llm_menu(user_id, models, current_key)
        await callback.message.edit_text(text, reply_markup=kb)
        return

    llm_client.set_user_model(user_id, model_key)
    cfg = models.get(model_key, {})
    title = cfg.get("title", "") or model_key
    text = (
        "Подменю моделей LLM.\n"
        f"Сейчас активна: `{model_key}` — {title}\n\n"
        "Выбери модель из списка:"
    )
    kb = bot_menu.build_llm_menu(user_id, models, model_key)
    await callback.message.edit_text(text, reply_markup=kb)
    await callback.answer(f"Модель переключена на {title}.")


@dp.callback_query(F.data == "action:today_events")
async def cb_today_events(callback: CallbackQuery) -> None:
    await callback.answer()
    await callback.message.answer("Загружаю события на сегодня...")
    result = await llm_client.get_today_events()
    await callback.message.answer(result)


@dp.callback_query(F.data == "action:mail_digest")
async def cb_mail_digest(callback: CallbackQuery) -> None:
    await callback.answer()
    await callback.message.answer("Собираю дайджест последних писем...")
    result = await llm_client.get_recent_emails()
    await callback.message.answer(result)


@dp.callback_query(F.data == "action:journal_today")
async def cb_journal_today(callback: CallbackQuery) -> None:
    user_id = callback.from_user.id
    await callback.answer()
    await callback.message.answer("Собираю дневник за сегодня...")
    date_str, content = await journal.generate_daily_journal(user_id)
    await callback.message.answer(
        f"Дневник за {date_str} сохранён в Obsidian.\n\n{content[:1500]}"
    )


@dp.callback_query(F.data == "action:reload_knowledge")
async def cb_reload_knowledge(callback: CallbackQuery) -> None:
    await callback.answer()
    await callback.message.answer("Загружаю базу знаний...")
    added = await asyncio.to_thread(memory.load_knowledge_base)
    await callback.message.answer(f"Готово. Добавлено новых фрагментов: {added}.")


@dp.callback_query(F.data == "action:reset_session")
async def cb_reset_session(callback: CallbackQuery) -> None:
    user_id = callback.from_user.id
    llm_client.reset_session(user_id)
    await callback.answer()
    await callback.message.answer(
        "История сессии очищена. Начинаем с чистого листа."
    )


@dp.callback_query(F.data == "hint:add_task")
async def cb_hint_add_task(callback: CallbackQuery) -> None:
    await callback.answer()
    await callback.message.answer(
        "Чтобы добавить задачу, напиши:\n`/add_task Название задачи`"
    )


@dp.callback_query(F.data == "hint:whois")
async def cb_hint_whois(callback: CallbackQuery) -> None:
    await callback.answer()
    await callback.message.answer(
        "Чтобы найти контакт, напиши:\n`/whois Имя_или_email`"
    )


@dp.callback_query(F.data == "hint:web")
async def cb_hint_web(callback: CallbackQuery) -> None:
    await callback.answer()
    await callback.message.answer(
        "Чтобы сделать веб-поиск, напиши:\n`/web запрос в интернет`"
    )


# ---------------------------------------------------------------------------
# Inline-меню и callback-хэндлеры
# ---------------------------------------------------------------------------


@dp.callback_query(F.data == "menu:main")
async def cb_menu_main(callback: CallbackQuery) -> None:
    user_id = callback.from_user.id
    text = (
        "Главное меню Nataly.\n"
        f"{_current_model_line(user_id)}\n\n"
        "Выбери раздел:"
    )
    await callback.message.edit_text(text, reply_markup=bot_menu.build_main_menu())
    await callback.answer()


@dp.callback_query(F.data == "menu:llm")
async def cb_menu_llm(callback: CallbackQuery) -> None:
    user_id = callback.from_user.id
    models = llm_client.available_models()
    if not models:
        await callback.message.edit_text(
            "Модели LLM сейчас не настроены. Проверь конфигурацию и API-ключи."
        )
        await callback.answer()
        return

    current_key = llm_client.get_user_model(user_id)
    cfg = models.get(current_key, {})
    title = cfg.get("title", "") or current_key
    text = (
        "Подменю моделей LLM.\n"
        f"Сейчас активна: `{current_key}` — {title}\n\n"
        "Выбери модель из списка:"
    )
    kb = bot_menu.build_llm_menu(user_id, models, current_key)
    await callback.message.edit_text(text, reply_markup=kb)
    await callback.answer()


@dp.callback_query(F.data == "menu:calendar")
async def cb_menu_calendar(callback: CallbackQuery) -> None:
    text = (
        "Календарь и задачи.\n"
        "Можно посмотреть события на сегодня и узнать, как добавлять задачи."
    )
    await callback.message.edit_text(text, reply_markup=bot_menu.build_calendar_menu())
    await callback.answer()


@dp.callback_query(F.data == "menu:mail")
async def cb_menu_mail(callback: CallbackQuery) -> None:
    text = (
        "Почта и контакты.\n"
        "Здесь можно собрать дайджест писем и узнать, как искать контакты."
    )
    await callback.message.edit_text(text, reply_markup=bot_menu.build_mail_menu())
    await callback.answer()


@dp.callback_query(F.data == "menu:journal")
async def cb_menu_journal(callback: CallbackQuery) -> None:
    text = (
        "Дневник и знания.\n"
        "Собери дневник за сегодня и обнови базу знаний."
    )
    await callback.message.edit_text(text, reply_markup=bot_menu.build_journal_menu())
    await callback.answer()


@dp.callback_query(F.data == "menu:service")
async def cb_menu_service(callback: CallbackQuery) -> None:
    text = (
        "Сервисные действия.\n"
        "Здесь можно сбросить сессию или закрыть меню."
    )
    await callback.message.edit_text(text, reply_markup=bot_menu.build_service_menu())
    await callback.answer()


@dp.callback_query(F.data == "menu:close")
async def cb_menu_close(callback: CallbackQuery) -> None:
    await callback.message.edit_reply_markup(reply_markup=None)
    await callback.answer("Меню скрыто.")


# ---------------------------------------------------------------------------
# Мультимодальные хэндлеры
# ---------------------------------------------------------------------------


async def _download_file(file_id: str) -> bytes:
    """Скачать файл из Telegram по file_id."""
    file = await bot.get_file(file_id)
    buf = io.BytesIO()
    await bot.download_file(file.file_path, buf)
    return buf.getvalue()


@dp.message(F.voice)
async def handle_voice(message: Message) -> None:
    user_id = message.from_user.id
    await bot.send_chat_action(message.chat.id, "typing")

    audio_data = await _download_file(message.voice.file_id)
    caption = message.caption or ""
    answer = await llm_client.ask(
        user_id, text=caption or None, audio_bytes=audio_data, audio_mime="audio/ogg"
    )
    for chunk in _split_message(answer):
        await message.answer(chunk)


@dp.message(F.audio)
async def handle_audio(message: Message) -> None:
    user_id = message.from_user.id
    await bot.send_chat_action(message.chat.id, "typing")

    audio_data = await _download_file(message.audio.file_id)
    mime = message.audio.mime_type or "audio/mpeg"
    caption = message.caption or ""
    answer = await llm_client.ask(
        user_id, text=caption or None, audio_bytes=audio_data, audio_mime=mime
    )
    for chunk in _split_message(answer):
        await message.answer(chunk)


@dp.message(F.photo)
async def handle_photo(message: Message) -> None:
    user_id = message.from_user.id
    await bot.send_chat_action(message.chat.id, "typing")

    photo = message.photo[-1]  # наибольшее разрешение
    img_data = await _download_file(photo.file_id)
    caption = message.caption or ""
    answer = await llm_client.ask(user_id, text=caption or None, images=[img_data])
    for chunk in _split_message(answer):
        await message.answer(chunk)


@dp.message(F.document)
async def handle_document(message: Message) -> None:
    user_id = message.from_user.id
    mime = message.document.mime_type or ""
    caption = message.caption or ""

    if mime.startswith("image/"):
        await bot.send_chat_action(message.chat.id, "typing")
        img_data = await _download_file(message.document.file_id)
        answer = await llm_client.ask(user_id, text=caption or None, images=[img_data])
    elif mime.startswith("audio/"):
        await bot.send_chat_action(message.chat.id, "typing")
        audio_data = await _download_file(message.document.file_id)
        answer = await llm_client.ask(
            user_id, text=caption or None, audio_bytes=audio_data, audio_mime=mime
        )
    else:
        answer = (
            "Пока я умею обрабатывать только изображения, аудио и текст. "
            "Этот тип файла я пока не поддерживаю."
        )

    for chunk in _split_message(answer):
        await message.answer(chunk)


# ---------------------------------------------------------------------------
# Обработка текстовых сообщений
# ---------------------------------------------------------------------------


@dp.message(F.text)
async def handle_message(message: Message) -> None:
    user_id = message.from_user.id
    user_text = message.text.strip()
    if not user_text:
        return

    await bot.send_chat_action(message.chat.id, "typing")
    answer = await llm_client.ask_chat(user_id, user_text)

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
    await llm_client.init()
    health_runner = await health.start_health_server()
    logger.info("Запуск бота...")
    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        await health_runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
