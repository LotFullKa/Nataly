"""
services/google_drive.py — базовые операции с Google Drive API v3.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from services.google_auth import get_credentials

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive"]


@dataclass
class DriveFile:
    id: str
    name: str
    mime_type: str = ""
    web_view_link: str = ""


def _file_from_api(item: dict[str, Any]) -> DriveFile:
    return DriveFile(
        id=item.get("id", ""),
        name=item.get("name", ""),
        mime_type=item.get("mimeType", ""),
        web_view_link=item.get("webViewLink", ""),
    )


def _get_service():
    creds = get_credentials(SCOPES)
    return build("drive", "v3", credentials=creds)


def find_files(
    query: str, mime_types: list[str] | None = None, max_results: int = 20
) -> list[DriveFile]:
    """Поиск файлов на Drive."""
    service = _get_service()
    q_parts = [f"name contains '{query}'"]
    if mime_types:
        mime_clause = " or ".join(f"mimeType='{m}'" for m in mime_types)
        q_parts.append(f"({mime_clause})")

    result = (
        service.files()
        .list(
            q=" and ".join(q_parts),
            pageSize=max_results,
            fields="files(id, name, mimeType, webViewLink)",
        )
        .execute()
    )
    return [_file_from_api(f) for f in result.get("files", [])]


def upload_file(
    path: Path,
    folder_id: str | None = None,
    mime_type: str | None = None,
) -> DriveFile:
    """Загрузить файл на Drive."""
    service = _get_service()

    file_metadata: dict[str, Any] = {"name": path.name}
    if folder_id:
        file_metadata["parents"] = [folder_id]

    media = MediaFileUpload(str(path), mimetype=mime_type, resumable=True)
    created = (
        service.files()
        .create(
            body=file_metadata,
            media_body=media,
            fields="id, name, mimeType, webViewLink",
        )
        .execute()
    )
    return _file_from_api(created)
