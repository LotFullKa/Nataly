"""Tests for llm_client.py — model management and session logic."""

from __future__ import annotations

from unittest.mock import patch, MagicMock, AsyncMock

import pytest

import llm_client


class TestModelManagement:
    def setup_method(self):
        llm_client.SUPPORTED_MODELS = {
            "gemini-flash": {"title": "Flash", "provider": "gemini", "model_name": "gemini-2.5-flash"},
            "claude-haiku": {"title": "Haiku", "provider": "anthropic", "model_name": "claude-haiku"},
        }
        llm_client.DEFAULT_MODEL_KEY = "gemini-flash"
        llm_client._user_models.clear()
        llm_client._sessions.clear()

    def test_available_models_excludes_anthropic_without_key(self):
        llm_client.ANTHROPIC_API_KEY = ""
        models = llm_client.available_models()
        assert "gemini-flash" in models
        assert "claude-haiku" not in models

    def test_available_models_includes_anthropic_with_key(self):
        llm_client.ANTHROPIC_API_KEY = "test-key"
        models = llm_client.available_models()
        assert "claude-haiku" in models

    def test_get_user_model_default(self):
        llm_client.ANTHROPIC_API_KEY = "test"
        model = llm_client.get_user_model(user_id=42)
        assert model == "gemini-flash"

    def test_set_and_get_user_model(self):
        llm_client.ANTHROPIC_API_KEY = "test"
        llm_client.set_user_model(42, "claude-haiku")
        assert llm_client.get_user_model(42) == "claude-haiku"

    def test_reset_session_clears_model_and_history(self):
        llm_client.set_user_model(42, "claude-haiku")
        llm_client._sessions[42] = [{"role": "user", "parts": ["hi"]}]
        llm_client.reset_session(42)
        assert 42 not in llm_client._user_models
        assert 42 not in llm_client._sessions


class TestSessionHistory:
    def setup_method(self):
        llm_client._sessions.clear()
        llm_client.SESSION_MAX_TURNS = 3

    def test_append_trims_history(self):
        uid = 1
        for i in range(10):
            llm_client._append_to_session(uid, f"q{i}", f"a{i}")
        assert len(llm_client._sessions[uid]) == 6  # 3 turns * 2

    def test_append_preserves_order(self):
        uid = 2
        llm_client._append_to_session(uid, "hello", "world")
        assert llm_client._sessions[uid][0]["role"] == "user"
        assert llm_client._sessions[uid][1]["role"] == "model"


class TestMemoryPrefix:
    @patch("llm_client.memory.build_memory_context")
    def test_returns_empty_when_no_context(self, mock_ctx):
        mock_ctx.return_value = None
        result = llm_client._memory_prefix("test", 1)
        assert result == []

    @patch("llm_client.memory.build_memory_context")
    def test_returns_pair_when_context_present(self, mock_ctx):
        mock_ctx.return_value = "[MEMORY] some facts"
        result = llm_client._memory_prefix("test", 1)
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "model"
