"""
services/google_people.py — работа с Google People API (контакты).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from googleapiclient.discovery import build

from services.google_auth import get_credentials

SCOPES = ["https://www.googleapis.com/auth/contacts.readonly"]


@dataclass
class Contact:
    resource_name: str
    name: str
    email: str | None = None
    phone: str | None = None


def _get_service():
    creds = get_credentials(SCOPES)
    return build("people", "v1", credentials=creds)


def search_contacts(query: str, page_size: int = 10) -> list[Contact]:
    """
    Ищет контакты пользователя по имени/почте/телефону.
    """
    service = _get_service()

    response = (
        service.people()
        .searchContacts(
            query=query,
            pageSize=page_size,
            readMask="names,emailAddresses,phoneNumbers",
        )
        .execute()
    )

    people: list[dict[str, Any]] = response.get("results", []) or []
    contacts: list[Contact] = []

    for item in people:
        person = item.get("person", {})
        names = person.get("names", []) or []
        emails = person.get("emailAddresses", []) or []
        phones = person.get("phoneNumbers", []) or []

        name = names[0].get("displayName") if names else ""
        email = emails[0].get("value") if emails else None
        phone = phones[0].get("value") if phones else None

        contacts.append(
            Contact(
                resource_name=person.get("resourceName", ""),
                name=name,
                email=email,
                phone=phone,
            )
        )

    return contacts

