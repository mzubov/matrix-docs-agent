"""The agent workflow graph.

Currently a single `generate` node; retrieval and tool nodes will slot in
around it as the agentic workflow grows. The state shape is the long-term one.
"""

from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from matrix_docs_agent.agent.prompts import SYSTEM_PROMPT


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph(
    model: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """Compile the agent graph.

    When a `checkpointer` is supplied, conversation history is persisted per
    `thread_id`: each turn is invoked with only the new message and the reducer
    accumulates prior turns from the checkpoint. Without one, the graph is
    stateless (used only where memory is not needed).
    """

    async def generate(state: AgentState) -> dict[str, list[AnyMessage]]:
        response = await model.ainvoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("generate", generate)
    builder.add_edge(START, "generate")
    builder.add_edge("generate", END)
    return builder.compile(checkpointer=checkpointer)
