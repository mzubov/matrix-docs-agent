"""AgentEvent -> ServerSentEvent encoding."""

import json

from matrix_agent_api import RunStartedEvent, TokenEvent
from matrix_docs_agent.api.sse import to_sse


def test_event_name_is_discriminator() -> None:
    sse = to_sse(TokenEvent(run_id="r1", text="Hello "))
    assert sse.event == "token"


def test_data_is_full_event_json() -> None:
    sse = to_sse(RunStartedEvent(run_id="r1"))
    assert sse.raw_data is not None
    assert json.loads(sse.raw_data) == {"type": "run_started", "run_id": "r1"}


def test_data_preserves_whitespace_in_token() -> None:
    sse = to_sse(TokenEvent(run_id="r1", text=" spaced "))
    assert sse.raw_data is not None
    assert json.loads(sse.raw_data)["text"] == " spaced "
