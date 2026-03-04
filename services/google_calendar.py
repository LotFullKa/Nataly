"""
services/google_calendar.py — работа с Google Calendar API v3.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

from googleapiclient.discovery import build

from services.google_auth import get_credentials

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/calendar"]


@dataclass
class CalendarEvent:
    id: str
    summary: str
    start: datetime | None = None
    end: datetime | None = None
    location: str = ""
    description: str = ""
    all_day: bool = False


def _parse_dt(raw: dict[str, Any]) -> tuple[datetime | None, bool]:
    """Разбирает блок start/end из Calendar API."""
    if "dateTime" in raw:
        return datetime.fromisoformat(raw["dateTime"]), False
    if "date" in raw:
        return datetime.fromisoformat(raw["date"]), True
    return None, False


def _event_from_api(item: dict[str, Any]) -> CalendarEvent:
    start_dt, all_day = _parse_dt(item.get("start", {}))
    end_dt, _ = _parse_dt(item.get("end", {}))
    return CalendarEvent(
        id=item.get("id", ""),
        summary=item.get("summary", "Без названия"),
        start=start_dt,
        end=end_dt,
        location=item.get("location", ""),
        description=item.get("description", ""),
        all_day=all_day,
    )


def _get_service():
    creds = get_credentials(SCOPES)
    return build("calendar", "v3", credentials=creds)


def list_events_for_date(target_date: date) -> list[CalendarEvent]:
    """Список событий на конкретную дату."""
    start = datetime.combine(target_date, datetime.min.time(), tzinfo=timezone.utc)
    end = datetime.combine(target_date, datetime.max.time(), tzinfo=timezone.utc)
    return list_events_range(start, end)


def list_events_range(
    start: datetime, end: datetime, calendar_id: str = "primary"
) -> list[CalendarEvent]:
    """Список событий в заданном интервале."""
    service = _get_service()
    result = (
        service.events()
        .list(
            calendarId=calendar_id,
            timeMin=start.isoformat(),
            timeMax=end.isoformat(),
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    return [_event_from_api(item) for item in result.get("items", [])]


def create_event(
    summary: str,
    start: datetime,
    end: datetime,
    description: str = "",
    location: str = "",
    calendar_id: str = "primary",
) -> CalendarEvent:
    """Создать событие в календаре."""
    service = _get_service()
    body: dict[str, Any] = {
        "summary": summary,
        "start": {"dateTime": start.isoformat()},
        "end": {"dateTime": end.isoformat()},
    }
    if description:
        body["description"] = description
    if location:
        body["location"] = location

    created = service.events().insert(calendarId=calendar_id, body=body).execute()
    return _event_from_api(created)
