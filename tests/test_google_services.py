"""Tests for services/google_*.py — mocked Google API calls."""

from __future__ import annotations

from datetime import date, datetime, timezone
from unittest.mock import patch, MagicMock

from services import google_calendar, google_tasks, google_drive


class TestGoogleCalendar:
    @patch("services.google_calendar._get_service")
    def test_list_events_for_date(self, mock_svc):
        mock_events = MagicMock()
        mock_events.list.return_value.execute.return_value = {
            "items": [
                {
                    "id": "evt1",
                    "summary": "Lunch",
                    "start": {"dateTime": "2026-03-04T12:00:00+03:00"},
                    "end": {"dateTime": "2026-03-04T13:00:00+03:00"},
                }
            ]
        }
        mock_svc.return_value.events.return_value = mock_events

        events = google_calendar.list_events_for_date(date(2026, 3, 4))
        assert len(events) == 1
        assert events[0].summary == "Lunch"
        assert not events[0].all_day

    @patch("services.google_calendar._get_service")
    def test_list_events_empty(self, mock_svc):
        mock_events = MagicMock()
        mock_events.list.return_value.execute.return_value = {"items": []}
        mock_svc.return_value.events.return_value = mock_events

        events = google_calendar.list_events_for_date(date(2026, 3, 4))
        assert events == []

    @patch("services.google_calendar._get_service")
    def test_create_event(self, mock_svc):
        mock_events = MagicMock()
        mock_events.insert.return_value.execute.return_value = {
            "id": "new_evt",
            "summary": "Meeting",
            "start": {"dateTime": "2026-03-04T14:00:00Z"},
            "end": {"dateTime": "2026-03-04T15:00:00Z"},
        }
        mock_svc.return_value.events.return_value = mock_events

        evt = google_calendar.create_event(
            summary="Meeting",
            start=datetime(2026, 3, 4, 14, tzinfo=timezone.utc),
            end=datetime(2026, 3, 4, 15, tzinfo=timezone.utc),
        )
        assert evt.id == "new_evt"
        assert evt.summary == "Meeting"


class TestGoogleTasks:
    @patch("services.google_tasks._get_service")
    def test_list_tasks(self, mock_svc):
        mock_tasks = MagicMock()
        mock_tasks.list.return_value.execute.return_value = {
            "items": [
                {"id": "t1", "title": "Buy milk", "status": "needsAction"},
                {"id": "t2", "title": "Done task", "status": "completed"},
            ]
        }
        mock_svc.return_value.tasks.return_value = mock_tasks

        tasks = google_tasks.list_tasks()
        assert len(tasks) == 2
        assert tasks[0].title == "Buy milk"
        assert tasks[1].status == "completed"

    @patch("services.google_tasks._get_service")
    def test_add_task(self, mock_svc):
        mock_tasks = MagicMock()
        mock_tasks.insert.return_value.execute.return_value = {
            "id": "t_new",
            "title": "New task",
            "status": "needsAction",
        }
        mock_svc.return_value.tasks.return_value = mock_tasks

        task = google_tasks.add_task(title="New task")
        assert task.id == "t_new"
        assert task.title == "New task"


class TestGoogleDrive:
    @patch("services.google_drive._get_service")
    def test_find_files(self, mock_svc):
        mock_files = MagicMock()
        mock_files.list.return_value.execute.return_value = {
            "files": [
                {"id": "f1", "name": "doc.txt", "mimeType": "text/plain"},
            ]
        }
        mock_svc.return_value.files.return_value = mock_files

        files = google_drive.find_files("doc")
        assert len(files) == 1
        assert files[0].name == "doc.txt"
