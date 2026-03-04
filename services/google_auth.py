"""
services/google_auth.py — OAuth 2.0 авторизация Google от имени пользователя.

Использование:
    creds = get_credentials(["https://www.googleapis.com/auth/calendar.readonly"])
    service = build("calendar", "v3", credentials=creds)

Первый запуск требует интерактивного OAuth-flow (открывает URL в консоли).
После этого refresh-token сохраняется в TOKEN_PATH и обновляется автоматически.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

logger = logging.getLogger(__name__)

CLIENT_SECRET_PATH = Path(
    os.environ.get("GOOGLE_CLIENT_SECRET", "client_secret.json")
)
TOKEN_PATH = Path(os.environ.get("GOOGLE_TOKEN_PATH", "google-tokens/token.json"))

ALL_SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/tasks",
    "https://www.googleapis.com/auth/drive",
    # Gmail: только чтение писем
    "https://www.googleapis.com/auth/gmail.readonly",
    # People API: чтение контактов
    "https://www.googleapis.com/auth/contacts.readonly",
]

_lock = threading.Lock()


def get_credentials(scopes: list[str] | None = None) -> Credentials:
    """
    Возвращает валидные OAuth-креды. При необходимости обновляет access token
    или запускает первичный OAuth-flow.
    """
    scopes = scopes or ALL_SCOPES

    with _lock:
        creds: Credentials | None = None

        if TOKEN_PATH.exists():
            creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), scopes)

        if creds and creds.valid:
            return creds

        if creds and creds.expired and creds.refresh_token:
            logger.info("Обновление Google OAuth access token...")
            creds.refresh(Request())
            _save_token(creds)
            return creds

        if not CLIENT_SECRET_PATH.exists():
            raise FileNotFoundError(
                f"Не найден файл {CLIENT_SECRET_PATH}. "
                "Положи client_secret.json от Google Cloud Console."
            )

        logger.info(
            "Запуск первичного OAuth-flow. Открой URL в браузере для авторизации."
        )
        flow = InstalledAppFlow.from_client_secrets_file(
            str(CLIENT_SECRET_PATH), scopes
        )
        creds = flow.run_local_server(port=0)
        _save_token(creds)
        return creds


def _save_token(creds: Credentials) -> None:
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    logger.info("Google OAuth token сохранён в %s", TOKEN_PATH)
