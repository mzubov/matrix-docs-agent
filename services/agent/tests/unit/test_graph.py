"""The single-node graph invokes the model with the system prompt prepended."""

from collections.abc import Iterator

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver

from matrix_docs_agent.agent.graph import build_graph
from matrix_docs_agent.agent.prompts import SYSTEM_PROMPT


class RecordingFakeChatModel(GenericFakeChatModel):
    """Captures the exact message list passed to the model."""

    calls: list[list[BaseMessage]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        self.calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _responses() -> Iterator[AIMessage]:
    return iter([AIMessage(content="A homeserver stores account data.")])


async def test_invoke_appends_ai_message() -> None:
    graph = build_graph(GenericFakeChatModel(messages=_responses()))
    state = await graph.ainvoke({"messages": [HumanMessage(content="What is a homeserver?")]})
    assert len(state["messages"]) == 2
    answer = state["messages"][-1]
    assert isinstance(answer, AIMessage)
    assert answer.text == "A homeserver stores account data."


async def test_system_prompt_prepended_and_history_preserved() -> None:
    model = RecordingFakeChatModel(messages=_responses())
    model.calls = []
    graph = build_graph(model)
    history = [
        HumanMessage(content="first question"),
        AIMessage(content="first answer"),
        HumanMessage(content="second question"),
    ]
    await graph.ainvoke({"messages": history})

    (call,) = model.calls
    assert isinstance(call[0], SystemMessage)
    assert call[0].text == SYSTEM_PROMPT
    assert [m.text for m in call[1:]] == [m.text for m in history]


async def test_checkpointer_accumulates_history_per_thread() -> None:
    graph = build_graph(
        GenericFakeChatModel(messages=iter([AIMessage(content="one"), AIMessage(content="two")])),
        MemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

    await graph.ainvoke({"messages": [HumanMessage(content="first")]}, config=config)
    state = await graph.ainvoke({"messages": [HumanMessage(content="second")]}, config=config)

    assert [m.content for m in state["messages"]] == ["first", "one", "second", "two"]


async def test_checkpointer_isolates_threads() -> None:
    graph = build_graph(
        GenericFakeChatModel(messages=iter([AIMessage(content="one"), AIMessage(content="two")])),
        MemorySaver(),
    )

    t1_config: RunnableConfig = {"configurable": {"thread_id": "t1"}}
    t2_config: RunnableConfig = {"configurable": {"thread_id": "t2"}}
    await graph.ainvoke({"messages": [HumanMessage(content="in t1")]}, config=t1_config)
    state = await graph.ainvoke({"messages": [HumanMessage(content="in t2")]}, config=t2_config)

    assert [m.content for m in state["messages"]] == ["in t2", "two"]
