"""Streamlit application entrypoint.

A minimal ChatGPT/Claude-style prototype: a sidebar listing chats with a
"New chat" button, a central message history, and a bottom input that streams
the agent's answer token-by-token. The UI renders from `st.session_state`; the
agent holds conversation memory server-side keyed by the chat id, so each turn
sends only the new message and its `conversation_id`.

The pure state helpers operate on a plain `MutableMapping` so they can be
unit-tested without a Streamlit runtime; `main()` passes `st.session_state`.
"""

from collections.abc import MutableMapping
from typing import Any
from uuid import uuid4

import streamlit as st
import structlog

from matrix_docs_ui import client, config, event_renderer
from matrix_docs_ui.logging import configure_logging

MAX_MESSAGE_CHARS = 8_000

log = structlog.get_logger()


def create_chat(state: MutableMapping[Any, Any]) -> str:
    """Add a new empty chat and make it current; return its id."""
    chat_id = uuid4().hex
    state["chats"][chat_id] = {"title": "New chat", "messages": []}
    state["current_id"] = chat_id
    return chat_id


def init_state(state: MutableMapping[Any, Any]) -> None:
    """Seed the chat store once; idempotent across reruns."""
    if "chats" not in state:
        state["chats"] = {}
    if not state.get("current_id"):
        create_chat(state)


def start_new_chat(state: MutableMapping[Any, Any]) -> str:
    """Start a new chat, reusing the current one if it is still empty.

    Prevents a pile of identical blank "New chat" entries when the button is
    clicked repeatedly without sending anything.
    """
    current = state["chats"].get(state.get("current_id"))
    if current is not None and not current["messages"]:
        return state["current_id"]
    return create_chat(state)


def derive_title(message: str, limit: int = 40) -> str:
    """Turn the first user message into a short sidebar title."""
    title = message.strip().replace("\n", " ")
    if len(title) > limit:
        title = title[:limit].rstrip() + "…"
    return title or "New chat"


def add_message(chat: dict[str, Any], role: str, content: str) -> None:
    """Append a message; set the chat title on the first user turn."""
    if role == "user" and not any(m["role"] == "user" for m in chat["messages"]):
        chat["title"] = derive_title(content)
    chat["messages"].append({"role": role, "content": content})


def _render_sources(container: Any, update: "event_renderer.SourcesUpdate") -> None:
    """Show the verification badge, resolved sources, and any warnings."""
    badge = "✓ Sources verified" if update.passed else "⚠ Some claims are unverified"
    label = f"{badge} ({len(update.sources)})" if update.sources else badge
    with container.expander(label, expanded=False):
        for source in update.sources:
            st.markdown(f"- [{source.section}]({source.source_url})")
        for warning in update.warnings:
            st.caption(f"⚠️ {warning}")


def main() -> None:
    st.set_page_config(page_title="Matrix Docs Agent", page_icon="💬")
    settings = config.UISettings()
    # Configure once per session; idempotent, so re-running is harmless.
    if not st.session_state.get("_logging_configured"):
        configure_logging(settings.log_level, settings.log_format)
        st.session_state["_logging_configured"] = True
    init_state(st.session_state)

    with st.sidebar:
        st.title("💬 Chats")
        if st.button("➕ New chat", key="new-chat", type="primary", use_container_width=True):
            start_new_chat(st.session_state)
        st.divider()
        current_id = st.session_state["current_id"]
        # Newest first, with the active chat highlighted.
        for chat_id, chat in reversed(st.session_state["chats"].items()):
            label = ("● " if chat_id == current_id else "○ ") + chat["title"]
            if st.button(label, key=f"chat-{chat_id}", use_container_width=True):
                st.session_state["current_id"] = chat_id

    chat = st.session_state["chats"][st.session_state["current_id"]]
    for message in chat["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about the Matrix protocol…", max_chars=MAX_MESSAGE_CHARS):
        # The chat id doubles as the server-side conversation/thread id.
        conversation_id = st.session_state["current_id"]
        add_message(chat, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

        request = client.build_request(prompt, conversation_id)
        with st.chat_message("assistant"):
            steps = st.container()
            placeholder = st.empty()
            sources_box = st.container()
            parts: list[str] = []
            for update in event_renderer.render_events(
                client.stream_events(request, base_url=settings.agent_api_url)
            ):
                if isinstance(update, event_renderer.AnswerChunk):
                    parts.append(update.text)
                    text = "".join(parts)
                    # Persist tokens into session_state as they arrive. If the user
                    # navigates away mid-stream, Streamlit aborts this run at the next
                    # st.* call, so anything not already stored would be lost.
                    if chat["messages"][-1]["role"] == "assistant":
                        chat["messages"][-1]["content"] = text
                    else:
                        chat["messages"].append({"role": "assistant", "content": text})
                    placeholder.markdown(text)
                elif isinstance(update, event_renderer.Progress):
                    steps.caption(f"• {update.label}")
                elif isinstance(update, event_renderer.PlanUpdate):
                    for objective in update.objectives:
                        steps.caption(f"  ↳ {objective}")
                elif isinstance(update, event_renderer.SourcesUpdate):
                    _render_sources(sources_box, update)

        if chat["messages"][-1]["role"] == "assistant":
            log.info(
                "message_processed",
                conversation_id=conversation_id,
                message_chars=len(prompt),
                answer_chars=len(chat["messages"][-1]["content"]),
            )


if __name__ == "__main__":
    main()
