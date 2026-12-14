"""Shared async retry helper for transient upstream network errors."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

_TRANSIENT_ERROR_NAMES = (
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "RemoteProtocolError",
)


def _is_transient_network_error(exc: BaseException) -> bool:
    if isinstance(exc, (OSError, TimeoutError, asyncio.TimeoutError)):
        return True
    return type(exc).__name__ in _TRANSIENT_ERROR_NAMES


async def retry_async_network_call(
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 1.0,
) -> T:
    """Retry an async upstream API call on transient TCP/DNS/timeout failures."""
    last_error: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await operation()
        except BaseException as exc:
            if not _is_transient_network_error(exc) or attempt >= max_attempts:
                raise
            last_error = exc
            await asyncio.sleep(base_delay_seconds * attempt)
    assert last_error is not None
    raise last_error
