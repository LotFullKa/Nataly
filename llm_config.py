"""
llm_config.py — загрузка конфигурации моделей LLM из YAML.

Формат файла models.yaml:

default_model: gemini-flash

models:
  gemini-flash:
    title: "Google Gemini 2.5 Flash"
    provider: "gemini"
    model_name: "gemini-2.5-flash"
    tier: "cheap"

  claude-haiku:
    title: "Anthropic Claude Haiku"
    provider: "anthropic"
    model_name: "claude-3-haiku-20240307"
    tier: "cheap"
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Any

import yaml


@lru_cache(maxsize=1)
def load_config() -> Dict[str, Any]:
    """
    Загружает YAML-конфиг моделей.
    Можно переопределить путь через переменную LLM_CONFIG_PATH.
    """
    config_path = Path(os.environ.get("LLM_CONFIG_PATH", "models.yaml"))
    if not config_path.exists():
        raise FileNotFoundError(f"Не найден файл конфигурации моделей: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if "models" not in data or not isinstance(data["models"], dict):
        raise ValueError("Некорректный формат models.yaml: отсутствует секция 'models'.")

    return data


def get_models() -> Dict[str, Dict[str, Any]]:
    """Возвращает словарь моделей из конфига."""
    cfg = load_config()
    models = cfg.get("models", {})
    assert isinstance(models, dict)
    return models  # type: ignore[return-value]


def get_default_model_key(models: Dict[str, Dict[str, Any]]) -> str:
    """Определяет ключ модели по умолчанию из конфига."""
    cfg = load_config()
    key = cfg.get("default_model")
    if isinstance(key, str) and key in models:
        return key
    # Фоллбек — берём первую модель из списка
    return next(iter(models), "gemini-flash")

