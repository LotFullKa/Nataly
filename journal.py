"""
journal.py — генерация и запись дневниковых записей в Obsidian vault.

Отвечает за:
- Сбор хронологии диалога за день (через memory.get_dialog_for_date)
- Формирование промпта для LLM
- Запись markdown-файла в папку `Дейли/` внутри knowledge/obsidian-vault
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Tuple
import subprocess
import logging

import memory

logger = logging.getLogger(__name__)


async def generate_daily_journal(
    user_id: int, target_date: date | None = None
) -> tuple[str, str]:
    """
    Высокоуровневый API: собирает таймлайн, генерирует дневник через LLM,
    записывает файл в Obsidian vault. Возвращает (date_str, content).
    """
    import llm_client  # отложенный импорт — разрыв циклической зависимости

    date_str = target_date.isoformat() if target_date else None
    date_str, timeline = build_daily_timeline(user_id, date_str)

    if not timeline:
        content = f"За {date_str} не было заметного диалога."
        write_journal_file(date_str, content)
        return date_str, content

    prompt = build_journal_prompt(date_str, timeline)
    content = await llm_client.generate_text(user_id, prompt)
    if not content:
        content = f"За {date_str} не удалось собрать содержательную запись."

    write_journal_file(date_str, content)
    return date_str, content


def build_daily_timeline(user_id: int, target_date: str | None = None) -> Tuple[str, str]:
    """
    Возвращает (date_str, timeline), где timeline — текстовая хронология диалога за день.
    Если диалога не было, timeline будет пустой строкой.
    """
    if target_date is None:
        target_date = datetime.now(timezone.utc).date().isoformat()

    dialog_items = memory.get_dialog_for_date(user_id, target_date)
    if not dialog_items:
        return target_date, ""

    lines: list[str] = []
    for item in dialog_items:
        ts = item["timestamp"]
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        time_str = dt.strftime("%H:%M")
        role = "Ты" if item["role"] == "user" else "Наташа"
        text = item["text"].replace("\n", " ").strip()
        lines.append(f"[{time_str}] {role}: {text}")

    timeline = "\n".join(lines)
    return target_date, timeline


def build_journal_prompt(date_str: str, timeline: str) -> str:
    """
    Строит промпт для LLM на основе таймлайна.
    """
    return (
        "У тебя есть диалог за день между пользователем и ИИ-ассистентом Наташей.\n"
        "Нужно написать человеческую дневниковую запись на русском языке в стиле Obsidian для файла "
        f"в папке `Дейли/{date_str}.md`.\n\n"
        "Требования к записи:\n"
        "- Пиши от первого лица, как будто это дневник пользователя.\n"
        "- Выделяй яркие моменты, мысли, решения, эмоции, выводы.\n"
        "- Делай запись аккуратной и читаемой, разбивай на абзацы и, при необходимости, маркеры.\n"
        "- Максимально используй wikilinks Obsidian: `[[Персоны/Имя]]`, `[[Компашки/Название]]`, "
        "`[[Поездки/Место]]`, `[[Проекты/Название]]`, если по тексту понятно, к кому/чему это относится.\n"
        "- Не выдумывай факты, опирайся только на диалог.\n"
        "- Не оборачивай диалог в блокquotes, просто пиши его как есть.\n"
        "- Не вставляй сам диалог целиком, только перескажи и структурируй.\n\n"
        "Вот хронология диалога за день:\n"
        "----------------------------------------\n"
        f"{timeline}\n"
        "----------------------------------------\n\n"
        "Теперь напиши итоговую дневниковую запись в markdown."
    )


def write_journal_file(date_str: str, content: str) -> Path:
    """
    Записывает дневниковую запись в файл `Дейли/YYYY-MM-DD.md` внутри knowledge/obsidian-vault.
    Возвращает путь к файлу.
    """
    base_dir = memory.KNOWLEDGE_DIR  # type: ignore[attr-defined]
    daily_dir = base_dir / "Дейли"
    daily_dir.mkdir(parents=True, exist_ok=True)

    path = daily_dir / f"{date_str}.md"
    path.write_text(content, encoding="utf-8")

    _sync_vault_git(date_str)

    return path


def _sync_vault_git(date_str: str) -> None:
    """
    Делает git add/commit/push в репозитории Obsidian vault.
    Ожидается, что:
      - knowledge/ указывает на рабочую копию репо (с .git или .gitfile),
      - в контейнер проброшены SSH-ключи/настройки для доступа к origin.
    Если что-то идёт не так — пишем warning и продолжаем работу.
    """
    vault_dir = memory.KNOWLEDGE_DIR  # type: ignore[attr-defined]

    try:
        # Проверяем, что это git-репозиторий
        res = subprocess.run(
            ["git", "-C", str(vault_dir), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or "true" not in res.stdout:
            logger.warning("Obsidian vault не выглядит как git-репозиторий: %s", vault_dir)
            return

        # Стадируем изменения
        subprocess.run(
            ["git", "-C", str(vault_dir), "add", "-A"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Проверяем, есть ли что коммитить
        status = subprocess.run(
            ["git", "-C", str(vault_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        if not status.stdout.strip():
            return

        # Коммит
        msg = f"journal: {date_str}"
        subprocess.run(
            ["git", "-C", str(vault_dir), "commit", "-m", msg],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Push
        subprocess.run(
            ["git", "-C", str(vault_dir), "push"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        logger.info("Обновления дневника за %s отправлены в git (obsidian-vault).", date_str)
    except Exception as e:  # pragma: no cover - защита от любых сбоев git
        logger.warning("Не удалось синхронизировать Obsidian vault с git: %s", e)


