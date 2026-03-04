"""Tests for journal.py — daily journal building and writing."""

from __future__ import annotations

from unittest.mock import patch, MagicMock
from pathlib import Path

import journal


class TestBuildDailyTimeline:
    @patch("journal.memory.get_dialog_for_date")
    def test_empty_dialog(self, mock_get):
        mock_get.return_value = []
        date_str, timeline = journal.build_daily_timeline(user_id=1)
        assert timeline == ""
        assert date_str  # should be today's date

    @patch("journal.memory.get_dialog_for_date")
    def test_formats_timeline(self, mock_get):
        mock_get.return_value = [
            {"role": "user", "text": "Привет", "timestamp": 1735689600},
            {"role": "model", "text": "Здравствуй!", "timestamp": 1735689660},
        ]
        date_str, timeline = journal.build_daily_timeline(user_id=1, target_date="2025-01-01")
        assert date_str == "2025-01-01"
        assert "Ты:" in timeline
        assert "Наташа:" in timeline
        assert "Привет" in timeline


class TestBuildJournalPrompt:
    def test_contains_timeline(self):
        prompt = journal.build_journal_prompt("2026-01-01", "test timeline")
        assert "test timeline" in prompt
        assert "2026-01-01" in prompt
        assert "дневниковую" in prompt.lower() or "дневник" in prompt.lower()


class TestWriteJournalFile:
    @patch("journal._sync_vault_git")
    @patch("journal.memory")
    def test_creates_file(self, mock_memory, mock_sync, tmp_path):
        mock_memory.KNOWLEDGE_DIR = tmp_path
        path = journal.write_journal_file("2026-03-01", "Test content")
        assert path.exists()
        assert path.read_text(encoding="utf-8") == "Test content"
        assert path.name == "2026-03-01.md"
        mock_sync.assert_called_once_with("2026-03-01")
