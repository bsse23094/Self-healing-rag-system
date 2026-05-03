from __future__ import annotations

from typing import Any, Literal

from src.config import get_settings


def grade_router(state: dict[str, Any]) -> Literal["pass", "fail"]:
    return "pass" if state.get("grade") == "pass" else "fail"


def retry_router(state: dict[str, Any]) -> Literal["retrieve", "give_up"]:
    retry_count = int(state.get("retry_count", 0))
    if retry_count < get_settings().max_retries:
        return "retrieve"
    return "give_up"
