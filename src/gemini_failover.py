from __future__ import annotations

from collections.abc import Callable
import time
from typing import TypeVar


T = TypeVar("T")


def error_details(exc: Exception) -> tuple[int | None, str, str]:
    message = str(exc).lower()
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    status = str(getattr(exc, "status", "")).lower()
    return status_code, status, message


def is_retryable_error(exc: Exception) -> bool:
    status_code, status, message = error_details(exc)
    return (
        status_code == 429
        or status_code == 500
        or status_code == 502
        or status_code == 503
        or status_code == 504
        or "429" in message
        or "500" in message
        or "502" in message
        or "503" in message
        or "504" in message
        or "quota" in message
        or "rate limit" in message
        or "resource_exhausted" in message
        or "resource_exhausted" in status
        or "timeout" in message
        or "timed out" in message
        or "connecttimeout" in message
        or "readtimeout" in message
        or "temporarily unavailable" in message
        or "connection attempt failed" in message
        or "unavailable" in message
        or "deadline_exceeded" in message
        or "internal" in status
        or "unavailable" in status
    )


class GeminiFailover:
    def __init__(self, api_keys: list[str], attempts_per_key: int = 2, base_delay_sec: float = 1.5):
        from google import genai

        if not api_keys:
            raise ValueError("GEMINI_API_KEYS or GEMINI_API_KEY is required for Gemini.")
        self._clients = [genai.Client(api_key=key) for key in api_keys]
        self._api_keys = api_keys
        self._active_index = 0
        self._attempts_per_key = max(1, attempts_per_key)
        self._base_delay_sec = max(0.0, base_delay_sec)

    @property
    def active_key_label(self) -> str:
        key = self._api_keys[self._active_index]
        return f"...{key[-6:]}" if len(key) > 6 else "***"

    def call(self, fn: Callable[[object], T]) -> T:
        errors: list[str] = []
        start_index = self._active_index
        for offset in range(len(self._clients)):
            index = (start_index + offset) % len(self._clients)
            self._active_index = index
            for attempt in range(1, self._attempts_per_key + 1):
                try:
                    return fn(self._clients[index])
                except Exception as exc:
                    if not is_retryable_error(exc):
                        raise
                    errors.append(f"key {index + 1} ({self.active_key_label}) attempt {attempt}: {exc}")
                    if attempt < self._attempts_per_key:
                        time.sleep(self._base_delay_sec * attempt)
            time.sleep(self._base_delay_sec)
        raise RuntimeError("All Gemini API keys failed with retryable errors. " + " | ".join(errors))
