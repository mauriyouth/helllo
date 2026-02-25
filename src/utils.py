"""Utility functions for the decision agentic system."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import yaml


def load_yaml(yaml_path: str | Path) -> dict[str, object]:
    """Load a YAML file and return its root mapping as a dict."""
    with open(yaml_path, encoding="utf-8") as f:
        raw: object = yaml.safe_load(f)

    if raw is None:
        return {}

    if not isinstance(raw, dict):
        raise TypeError(f"{yaml_path}: expected a YAML mapping at root, got {type(raw).__name__}")

    return raw


def load_prompt_from_file(yaml_file: str | Path, language: str) -> str:
    """Utility helpers that load a YAML configuration file and extract a system prompt"""
    config = load_yaml(yaml_file)

    system_prompt_obj = config.get("system_prompt")
    if not isinstance(system_prompt_obj, Mapping):
        raise KeyError(f"{yaml_file}: expected 'system_prompt' to be a mapping")

    lang_block_obj = system_prompt_obj.get(language)
    if not isinstance(lang_block_obj, Mapping):
        raise KeyError(f"{yaml_file}: expected 'system_prompt.{language}' to be a mapping")

    prompt_obj = lang_block_obj.get("v0")
    if not isinstance(prompt_obj, str):
        raise KeyError(f"{yaml_file}: missing or non-string 'v0' under system_prompt.{language}")

    return prompt_obj
