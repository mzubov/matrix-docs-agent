"""End-to-end app flow via Streamlit's headless AppTest runner."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from matrix_agent_api import (
    AgentAPIError,
    AgentEvent,
    CitationStatusEvent,
    ErrorInfo,
    PlanEvent,
    PlanTask,
    RetrievalEvent,
    RunCompletedEvent,
    RunStartedEvent,
    SourceRef,
    StageEvent,
    TokenEvent,
)
from matrix_docs_ui import client

APP_PATH = str(Path(__file__).resolve().parents[2] / "src" / "matrix_docs_ui" / "app.py")


def _fake_stream(*_args: object, **_kwargs: object) -> Iterator[AgentEvent]:
    yield RunStartedEvent(run_id="r1")
    yield TokenEvent(run_id="r1", text="Hello ")
    yield TokenEvent(run_id="r1", text="world")
    yield RunCompletedEvent(run_id="r1", answer="Hello world")


def test_happy_path_streams_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "stream_events", _fake_stream)
    at = AppTest.from_file(APP_PATH).run()
    at.chat_input[0].set_value("what is matrix?").run()

    assert not at.exception
    chat = at.session_state["chats"][at.session_state["current_id"]]
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant"]
    assert chat["messages"][1]["content"] == "Hello world"
    assert chat["title"] == "what is matrix?"
    assert any("Hello world" in md.value for md in at.markdown)


def _rich_stream(*_args: object, **_kwargs: object) -> Iterator[AgentEvent]:
    yield RunStartedEvent(run_id="r1")
    yield StageEvent(run_id="r1", node="route_request", status="started")
    yield PlanEvent(run_id="r1", tasks=[PlanTask(id="t1", objective="find homeserver def")])
    yield StageEvent(run_id="r1", node="synthesize_answer", status="started")
    yield RetrievalEvent(run_id="r1", task_id="t1", chunk_count=2, status="strong")
    yield TokenEvent(run_id="r1", text="A homeserver. [E1]")
    yield CitationStatusEvent(
        run_id="r1",
        passed=True,
        sources=[
            SourceRef(
                title="Homeserver",
                section="Client-Server API > Homeserver",
                source_url="https://spec.matrix.org/v1.19/#homeserver",
            )
        ],
    )
    yield RunCompletedEvent(run_id="r1", answer="A homeserver. [E1]")


def test_progress_and_sources_render(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "stream_events", _rich_stream)
    at = AppTest.from_file(APP_PATH).run()
    at.chat_input[0].set_value("what is a homeserver?").run()

    assert not at.exception
    chat = at.session_state["chats"][at.session_state["current_id"]]
    assert chat["messages"][1]["content"] == "A homeserver. [E1]"
    # Progress steps and plan objectives render as captions.
    captions = [c.value for c in at.caption]
    assert any("Routing the question" in c for c in captions)
    assert any("find homeserver def" in c for c in captions)
    # The resolved source link renders in the sources expander.
    assert any("spec.matrix.org" in md.value for md in at.markdown)


def test_error_path_shows_readable_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def raising(*_args: object, **_kwargs: object) -> Iterator[AgentEvent]:
        raise AgentAPIError(502, ErrorInfo(code="upstream_error", message="llm down"))
        yield  # pragma: no cover

    monkeypatch.setattr(client, "stream_events", raising)
    at = AppTest.from_file(APP_PATH).run()
    at.chat_input[0].set_value("hi").run()

    assert not at.exception
    assert any("⚠️" in md.value and "llm down" in md.value for md in at.markdown)


def test_new_chat_and_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client, "stream_events", _fake_stream)
    at = AppTest.from_file(APP_PATH).run()

    first_id = at.session_state["current_id"]
    at.chat_input[0].set_value("first").run()

    # "New chat" is the first sidebar button; clicking it starts a fresh chat.
    at.sidebar.button[0].click().run()
    assert len(at.session_state["chats"]) == 2
    assert at.session_state["current_id"] != first_id

    # Selecting the original chat button restores it as current.
    selectors = [b for b in at.sidebar.button if b.key == f"chat-{first_id}"]
    assert selectors
    selectors[0].click().run()
    assert at.session_state["current_id"] == first_id


def test_answer_persists_after_navigating_away_and_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client, "stream_events", _fake_stream)
    at = AppTest.from_file(APP_PATH).run()

    first_id = at.session_state["current_id"]
    at.chat_input[0].set_value("what is matrix?").run()

    # Navigate to a new chat, then back to the first one.
    at.sidebar.button[0].click().run()
    back = [b for b in at.sidebar.button if b.key == f"chat-{first_id}"]
    back[0].click().run()

    # The streamed answer must still be stored and re-rendered, not lost.
    first_chat = at.session_state["chats"][first_id]
    assert [m["role"] for m in first_chat["messages"]] == ["user", "assistant"]
    assert first_chat["messages"][1]["content"] == "Hello world"
    assert any("Hello world" in md.value for md in at.markdown)
