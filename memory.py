"""
memory.py — Модуль долгосрочной памяти на базе ChromaDB.

Отвечает за:
- Загрузку корпуса знаний из папки /knowledge (файлы .txt и .md)
- Сохранение фрагментов диалога в векторную базу
- Семантический поиск релевантного контекста перед запросом к Gemini
"""

import os
import time
import hashlib
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

logger = logging.getLogger(__name__)


# Папка с корпусом знаний (в Docker можно смонтировать сюда Obsidian vault)
KNOWLEDGE_DIR = Path(os.environ.get("OBSIDIAN_VAULT_PATH", "knowledge"))
CHROMA_PATH = Path("chroma_db")

# Папки внутри knowledge, которые не индексируем (служебные папки Obsidian и т.п.)
KNOWLEDGE_SKIP_DIRS = {".obsidian", ".trash", ".git"}

KNOWLEDGE_COLLECTION = "knowledge_base"
HISTORY_COLLECTION = "dialog_history"

# TTL для истории диалогов (по умолчанию ~4 месяца)
HISTORY_TTL_DAYS = int(os.environ.get("HISTORY_TTL_DAYS", str(4 * 30)))

# Используем встроенную модель ChromaDB (all-MiniLM-L6-v2 через sentence-transformers)
_embedding_fn = embedding_functions.DefaultEmbeddingFunction()


def _get_client() -> chromadb.PersistentClient:
    CHROMA_PATH.mkdir(exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_PATH),
        settings=Settings(anonymized_telemetry=False),
    )


def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Разбивает текст на перекрывающиеся фрагменты по символам."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 20]


def _file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------


def load_knowledge_base() -> int:
    """
    Сканирует папку knowledge/ и индексирует новые или изменённые файлы.
    Возвращает количество добавленных чанков.
    """
    client = _get_client()
    collection = client.get_or_create_collection(
        name=KNOWLEDGE_COLLECTION,
        embedding_function=_embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    if not KNOWLEDGE_DIR.exists():
        logger.warning("Папка знаний не найдена: %s", KNOWLEDGE_DIR)
        return 0

    added = 0
    files = []
    for ext in ("*.txt", "*.md"):
        for path in KNOWLEDGE_DIR.rglob(ext):
            # Пропускаем файлы внутри служебных папок
            if any(
                part in KNOWLEDGE_SKIP_DIRS
                for part in path.relative_to(KNOWLEDGE_DIR).parts
            ):
                continue
            files.append(path)

    if not files:
        logger.warning("Папка knowledge/ пуста — база знаний не загружена.")
        return 0

    for file_path in files:
        file_hash = _file_hash(file_path)
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        chunks = _chunk_text(text)

        for i, chunk in enumerate(chunks):
            doc_id = f"{file_path.stem}_{file_hash}_{i}"

            # Пропускаем уже загруженные чанки
            existing = collection.get(ids=[doc_id])
            if existing["ids"]:
                continue

            collection.add(
                documents=[chunk],
                ids=[doc_id],
                metadatas=[{"source": file_path.name, "chunk": i}],
            )
            added += 1

    logger.info(f"База знаний: добавлено {added} новых чанков из {len(files)} файлов.")
    return added


def search_knowledge(query: str, n_results: int = 5) -> list[str]:
    """Семантический поиск по корпусу знаний. Возвращает список релевантных фрагментов."""
    client = _get_client()
    try:
        collection = client.get_collection(
            name=KNOWLEDGE_COLLECTION,
            embedding_function=_embedding_fn,
        )
    except Exception:
        return []

    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, count),
    )
    return results["documents"][0] if results["documents"] else []


def save_dialog_turn(user_id: int, role: str, text: str, turn_id: str) -> None:
    """Сохраняет одну реплику диалога в историю."""
    now = datetime.now(timezone.utc)
    ts = int(now.timestamp())
    date_str = now.date().isoformat()

    client = _get_client()
    collection = client.get_or_create_collection(
        name=HISTORY_COLLECTION,
        embedding_function=_embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        documents=[text],
        ids=[turn_id],
        metadatas=[
            {
                "user_id": user_id,
                "role": role,
                "timestamp": ts,
                "date": date_str,
            }
        ],
    )


def search_history(query: str, user_id: int, n_results: int = 5) -> list[str]:
    """Семантический поиск по истории диалогов конкретного пользователя."""
    cutoff = int(
        (datetime.now(timezone.utc) - timedelta(days=HISTORY_TTL_DAYS)).timestamp()
    )

    client = _get_client()
    try:
        collection = client.get_collection(
            name=HISTORY_COLLECTION,
            embedding_function=_embedding_fn,
        )
    except Exception:
        return []

    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, count),
        where={
            "$and": [
                {"user_id": user_id},
                {"timestamp": {"$gte": cutoff}},
            ]
        },
    )
    return results["documents"][0] if results["documents"] else []


def get_dialog_for_date(user_id: int, date_str: str) -> List[Dict[str, Any]]:
    """
    Возвращает список реплик за указанную дату для пользователя:
    [{role, text, timestamp}, ...] в хронологическом порядке.
    Учитывается TTL (старые данные игнорируются).
    """
    cutoff = int(
        (datetime.now(timezone.utc) - timedelta(days=HISTORY_TTL_DAYS)).timestamp()
    )

    client = _get_client()
    try:
        collection = client.get_collection(
            name=HISTORY_COLLECTION,
            embedding_function=_embedding_fn,
        )
    except Exception:
        return []

    res = collection.get(
        where={
            "$and": [
                {"user_id": user_id},
                {"date": date_str},
                {"timestamp": {"$gte": cutoff}},
            ]
        },
        include=["documents", "metadatas"],
    )

    docs = res.get("documents") or []
    metas = res.get("metadatas") or []

    items: List[Dict[str, Any]] = []
    for doc, meta in zip(docs, metas):
        text = doc if isinstance(doc, str) else (doc[0] if doc else "")
        ts = meta.get("timestamp", 0)
        role = meta.get("role", "user")
        items.append({"role": role, "text": text, "timestamp": ts})

    items.sort(key=lambda x: x["timestamp"])
    return items


def get_dialog_range(
    user_id: int, start_date: str, end_date: str
) -> List[Dict[str, Any]]:
    """
    Возвращает реплики за диапазон дат [start_date, end_date] (ISO-формат YYYY-MM-DD).
    Результат: [{role, text, timestamp, date}, ...] отсортированный по времени.
    """
    cutoff = int(
        (datetime.now(timezone.utc) - timedelta(days=HISTORY_TTL_DAYS)).timestamp()
    )

    client = _get_client()
    try:
        collection = client.get_collection(
            name=HISTORY_COLLECTION,
            embedding_function=_embedding_fn,
        )
    except Exception:
        return []

    res = collection.get(
        where={
            "$and": [
                {"user_id": user_id},
                {"date": {"$gte": start_date}},
                {"date": {"$lte": end_date}},
                {"timestamp": {"$gte": cutoff}},
            ]
        },
        include=["documents", "metadatas"],
    )

    docs = res.get("documents") or []
    metas = res.get("metadatas") or []

    items: List[Dict[str, Any]] = []
    for doc, meta in zip(docs, metas):
        text = doc if isinstance(doc, str) else (doc[0] if doc else "")
        items.append(
            {
                "role": meta.get("role", "user"),
                "text": text,
                "timestamp": meta.get("timestamp", 0),
                "date": meta.get("date", ""),
            }
        )

    items.sort(key=lambda x: x["timestamp"])
    return items


def build_memory_context(query: str, user_id: int) -> Optional[str]:
    """
    Собирает единый блок памяти для вставки в промпт:
    релевантные факты из базы знаний + фрагменты прошлых диалогов.
    """
    knowledge_hits = search_knowledge(query)
    history_hits = search_history(query, user_id)

    parts = []
    if knowledge_hits:
        facts = "\n".join(f"- {h}" for h in knowledge_hits)
        parts.append(f"[MEMORY: факты о пользователе]\n{facts}")
    if history_hits:
        history = "\n".join(f"- {h}" for h in history_hits)
        parts.append(f"[MEMORY: из прошлых диалогов]\n{history}")

    return "\n\n".join(parts) if parts else None
