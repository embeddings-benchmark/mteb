from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def _reject_str(**values: Iterable[str] | None) -> None:
    """Raise if a filter is a single string, which would be read as a sequence of characters."""
    for name, value in values.items():
        if isinstance(value, str):
            raise TypeError(
                f"`{name}` must be a list of strings, got the string {value!r}. "
                f"Pass [{value!r}] instead."
            )
