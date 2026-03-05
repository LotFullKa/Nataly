from __future__ import annotations

from typing import Any, Dict

from aiogram.types import InlineKeyboardMarkup
from aiogram.utils.keyboard import InlineKeyboardBuilder


def build_main_menu() -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    builder.button(text="🤖 Модель LLM", callback_data="menu:llm")
    builder.button(text="📅 Календарь и задачи", callback_data="menu:calendar")
    builder.button(text="📨 Почта и контакты", callback_data="menu:mail")
    builder.button(text="📓 Дневник и знания", callback_data="menu:journal")
    builder.button(text="⚙️ Сервис", callback_data="menu:service")
    builder.adjust(1)
    return builder.as_markup()


def build_llm_menu(
    user_id: int, models: Dict[str, Dict[str, Any]], current_key: str
) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()

    for key, cfg in models.items():
        title = cfg.get("title") or key
        prefix = "✅ " if key == current_key else ""
        builder.button(text=f"{prefix}{title}", callback_data=f"model:set:{key}")

    builder.adjust(1)
    builder.button(text="⬅️ Назад", callback_data="menu:main")
    return builder.as_markup()


def build_calendar_menu() -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    builder.button(text="📅 События на сегодня", callback_data="action:today_events")
    builder.button(text="➕ Как добавить задачу", callback_data="hint:add_task")
    builder.button(text="⬅️ Назад", callback_data="menu:main")
    builder.adjust(1)
    return builder.as_markup()


def build_mail_menu() -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    builder.button(text="📨 Дайджест писем", callback_data="action:mail_digest")
    builder.button(text="👤 Как найти контакт", callback_data="hint:whois")
    builder.button(text="⬅️ Назад", callback_data="menu:main")
    builder.adjust(1)
    return builder.as_markup()


def build_journal_menu() -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    builder.button(text="📓 Дневник за сегодня", callback_data="action:journal_today")
    builder.button(
        text="📚 Перезагрузить базу знаний",
        callback_data="action:reload_knowledge",
    )
    builder.button(text="⬅️ Назад", callback_data="menu:main")
    builder.adjust(1)
    return builder.as_markup()


def build_service_menu() -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    builder.button(text="♻️ Сбросить сессию", callback_data="action:reset_session")
    builder.button(text="✖️ Закрыть меню", callback_data="menu:close")
    builder.button(text="⬅️ Назад", callback_data="menu:main")
    builder.adjust(1)
    return builder.as_markup()

