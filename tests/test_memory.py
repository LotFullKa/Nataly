"""Tests for memory.py — dialog storage and retrieval."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import memory


def _make_collection_mock(docs, metas, ids=None):
    """Build a mock ChromaDB collection that returns given docs/metas."""
    col = MagicMock()
    col.get.return_value = {
        "documents": docs,
        "metadatas": metas,
        "ids": ids or [str(i) for i in range(len(docs))],
    }
    col.count.return_value = len(docs)
    return col


class TestGetDialogForDate:
    @patch("memory._get_client")
    def test_returns_sorted_items(self, mock_client):
        docs = ["hello", "world", "mid"]
        metas = [
            {"role": "user", "timestamp": 100, "date": "2026-01-01"},
            {"role": "model", "timestamp": 300, "date": "2026-01-01"},
            {"role": "user", "timestamp": 200, "date": "2026-01-01"},
        ]
        col = _make_collection_mock(docs, metas)
        mock_client.return_value.get_collection.return_value = col

        items = memory.get_dialog_for_date(user_id=1, date_str="2026-01-01")

        assert len(items) == 3
        assert items[0]["text"] == "hello"
        assert items[1]["text"] == "mid"
        assert items[2]["text"] == "world"
        assert items[0]["timestamp"] < items[1]["timestamp"] < items[2]["timestamp"]

    @patch("memory._get_client")
    def test_returns_empty_on_missing_collection(self, mock_client):
        mock_client.return_value.get_collection.side_effect = Exception("not found")
        items = memory.get_dialog_for_date(user_id=1, date_str="2026-01-01")
        assert items == []


class TestGetDialogRange:
    @patch("memory._get_client")
    def test_returns_items_with_date_field(self, mock_client):
        docs = ["a", "b"]
        metas = [
            {"role": "user", "timestamp": 100, "date": "2026-01-01"},
            {"role": "model", "timestamp": 200, "date": "2026-01-02"},
        ]
        col = _make_collection_mock(docs, metas)
        mock_client.return_value.get_collection.return_value = col

        items = memory.get_dialog_range(
            user_id=1, start_date="2026-01-01", end_date="2026-01-02"
        )

        assert len(items) == 2
        assert items[0]["date"] == "2026-01-01"
        assert items[1]["date"] == "2026-01-02"

    @patch("memory._get_client")
    def test_empty_on_error(self, mock_client):
        mock_client.return_value.get_collection.side_effect = Exception("nope")
        items = memory.get_dialog_range(
            user_id=1, start_date="2026-01-01", end_date="2026-01-02"
        )
        assert items == []
