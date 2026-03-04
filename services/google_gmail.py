"""
services/google_gmail.py — работа с Gmail API.

Используется для чтения последних писем и построения дайджестов.
"""

from __future__ import annotations

import email.utils
from dataclasses import dataclass
from datetime import datetime
from typing import Any, List

from googleapiclient.discovery import build

from services.google_auth import get_credentials

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


@dataclass
class EmailSummary:
    id: str
    thread_id: str
    from_addr: str
    to: str
    subject: str
    snippet: str
    date: datetime | None
    is_unread: bool
    labels: List[str]


def _get_service():
    creds = get_credentials(SCOPES)
    return build("gmail", "v1", credentials=creds)


def _parse_header(headers: list[dict[str, Any]], name: str) -> str:
    for h in headers:
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


def _parse_date(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return email.utils.parsedate_to_datetime(value)
    except Exception:
        return None


def list_recent_emails(
    max_results: int = 10,
    query: str | None = None,
    label_ids: list[str] | None = None,
) -> list[EmailSummary]:
    """
    Возвращает список последних писем в виде EmailSummary.
    По умолчанию — INBOX, только id/snippet и базовые заголовки.
    """
    service = _get_service()
    label_ids = label_ids or ["INBOX"]

    resp = (
        service.users()
        .messages()
        .list(
            userId="me",
            maxResults=max_results,
            q=query or "",
            labelIds=label_ids,
        )
        .execute()
    )
    messages = resp.get("messages", []) or []

    result: list[EmailSummary] = []
    for m in messages:
        msg = (
            service.users()
            .messages()
            .get(userId="me", id=m["id"], format="metadata", metadataHeaders=["From", "To", "Subject", "Date"])
            .execute()
        )
        headers = msg.get("payload", {}).get("headers", []) or []
        from_addr = _parse_header(headers, "From")
        to = _parse_header(headers, "To")
        subject = _parse_header(headers, "Subject")
        date_hdr = _parse_header(headers, "Date")
        dt = _parse_date(date_hdr)
        labels = msg.get("labelIds", []) or []
        is_unread = "UNREAD" in labels
        snippet = msg.get("snippet", "")

        result.append(
            EmailSummary(
                id=msg.get("id", ""),
                thread_id=msg.get("threadId", ""),
                from_addr=from_addr,
                to=to,
                subject=subject,
                snippet=snippet,
                date=dt,
                is_unread=is_unread,
                labels=labels,
            )
        )

    return result


def format_digest(emails: list[EmailSummary]) -> str:
    """
    Строит человекочитаемый дайджест писем для ответа пользователю.
    """
    if not emails:
        return "В почтовом ящике сейчас нет новых писем."

    lines: list[str] = []
    for e in emails:
        dt_str = e.date.strftime("%Y-%m-%d %H:%M") if e.date else ""
        status = "🆕 " if e.is_unread else ""
        lines.append(f"{status}{dt_str} — {e.from_addr} — {e.subject}")
        if e.snippet:
            lines.append(f"    {e.snippet}")

    return "Последние письма в INBOX:\n" + "\n".join(lines)

