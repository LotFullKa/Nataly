"""Shared fixtures for Nataly tests."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("TELEGRAM_TOKEN", "test-token")
os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("OBSIDIAN_VAULT_PATH", "/tmp/nataly-test-vault")
