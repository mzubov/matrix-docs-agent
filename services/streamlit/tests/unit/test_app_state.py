"""Pure chat-state helpers work without a Streamlit runtime."""

from typing import Any

from matrix_docs_ui import app


def test_init_state_seeds_one_chat() -> None:
    state: dict[str, Any] = {}
    app.init_state(state)
    assert state["chats"]
    assert state["current_id"] in state["chats"]
    assert state["chats"][state["current_id"]]["messages"] == []


def test_init_state_is_idempotent() -> None:
    state: dict[str, Any] = {}
    app.init_state(state)
    first_id = state["current_id"]
    app.init_state(state)
    assert state["current_id"] == first_id
    assert len(state["chats"]) == 1


def test_create_chat_switches_current_and_is_unique() -> None:
    state: dict[str, Any] = {}
    app.init_state(state)
    first_id = state["current_id"]
    new_id = app.create_chat(state)
    assert new_id != first_id
    assert state["current_id"] == new_id
    assert len(state["chats"]) == 2


def test_start_new_chat_reuses_empty_current() -> None:
    state: dict[str, Any] = {}
    app.init_state(state)
    first_id = state["current_id"]
    # Current chat is empty, so no pile of blank chats is created.
    returned = app.start_new_chat(state)
    assert returned == first_id
    assert len(state["chats"]) == 1


def test_start_new_chat_creates_when_current_has_messages() -> None:
    state: dict[str, Any] = {}
    app.init_state(state)
    first_id = state["current_id"]
    app.add_message(state["chats"][first_id], "user", "hi")
    new_id = app.start_new_chat(state)
    assert new_id != first_id
    assert state["current_id"] == new_id
    assert len(state["chats"]) == 2


def test_derive_title_truncates_and_strips() -> None:
    assert app.derive_title("  hello  ") == "hello"
    long = "x" * 100
    title = app.derive_title(long)
    assert len(title) <= 41 and title.endswith("…")
    assert app.derive_title("   ") == "New chat"


def test_add_message_sets_title_on_first_user_turn_only() -> None:
    chat: dict[str, Any] = {"title": "New chat", "messages": []}
    app.add_message(chat, "user", "first question")
    assert chat["title"] == "first question"
    app.add_message(chat, "assistant", "an answer")
    app.add_message(chat, "user", "second question")
    assert chat["title"] == "first question"
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant", "user"]
