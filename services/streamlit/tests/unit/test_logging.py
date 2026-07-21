"""configure_logging wires structlog + stdlib to one renderer."""

import json
import logging
from collections.abc import Iterator

import pytest

from matrix_docs_ui.logging import configure_logging


@pytest.fixture(autouse=True)
def _restore_root_logging() -> Iterator[None]:
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    yield
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


def _format_record(message: str) -> str:
    root = logging.getLogger()
    assert len(root.handlers) == 1
    handler = root.handlers[0]
    record = logging.LogRecord("t", logging.WARNING, __file__, 1, message, None, None)
    return handler.format(record)


def test_json_format_emits_valid_json() -> None:
    configure_logging("info", "json")
    assert logging.getLogger().level == logging.INFO
    payload = json.loads(_format_record("hello world"))
    assert payload["event"] == "hello world"
    assert payload["level"] == "warning"


def test_console_format_is_not_json() -> None:
    configure_logging("debug", "console")
    assert logging.getLogger().level == logging.DEBUG
    rendered = _format_record("hello world")
    assert "hello world" in rendered
    with pytest.raises(json.JSONDecodeError):
        json.loads(rendered)
