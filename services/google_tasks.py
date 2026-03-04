"""
services/google_tasks.py — работа с Google Tasks API v1.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from googleapiclient.discovery import build

from services.google_auth import get_credentials

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/tasks"]


@dataclass
class TaskItem:
    id: str
    title: str
    notes: str = ""
    due: str = ""
    status: str = "needsAction"
    completed: str = ""


def _task_from_api(item: dict[str, Any]) -> TaskItem:
    return TaskItem(
        id=item.get("id", ""),
        title=item.get("title", ""),
        notes=item.get("notes", ""),
        due=item.get("due", ""),
        status=item.get("status", "needsAction"),
        completed=item.get("completed", ""),
    )


def _get_service():
    creds = get_credentials(SCOPES)
    return build("tasks", "v1", credentials=creds)


def list_task_lists() -> list[dict[str, str]]:
    """Возвращает список таск-листов [{id, title}, ...]."""
    service = _get_service()
    result = service.tasklists().list().execute()
    return [
        {"id": tl["id"], "title": tl.get("title", "")}
        for tl in result.get("items", [])
    ]


def list_tasks(
    list_id: str = "@default", completed: bool | None = None
) -> list[TaskItem]:
    """Список задач в таск-листе."""
    service = _get_service()
    kwargs: dict[str, Any] = {"tasklist": list_id}
    if completed is True:
        kwargs["showCompleted"] = True
        kwargs["showHidden"] = True
    elif completed is False:
        kwargs["showCompleted"] = False

    result = service.tasks().list(**kwargs).execute()
    return [_task_from_api(item) for item in result.get("items", [])]


def add_task(
    title: str,
    notes: str | None = None,
    due: datetime | None = None,
    list_id: str = "@default",
) -> TaskItem:
    """Создать задачу."""
    service = _get_service()
    body: dict[str, Any] = {"title": title}
    if notes:
        body["notes"] = notes
    if due:
        body["due"] = due.isoformat() + "Z"

    created = service.tasks().insert(tasklist=list_id, body=body).execute()
    return _task_from_api(created)


def complete_task(task_id: str, list_id: str = "@default") -> None:
    """Пометить задачу выполненной."""
    service = _get_service()
    task = service.tasks().get(tasklist=list_id, task=task_id).execute()
    task["status"] = "completed"
    service.tasks().update(tasklist=list_id, task=task_id, body=task).execute()
