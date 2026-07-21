"""`route_request` — LLM structured classification of the user's turn."""

from __future__ import annotations

from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage

from matrix_docs_agent.agent.prompts import ROUTER_PROMPT
from matrix_docs_agent.agent.schemas import RouteDecision


async def classify_route(model: BaseChatModel, messages: list[AnyMessage]) -> RouteDecision:
    """Classify intent and soft retrieval hints from the conversation so far."""
    structured = model.with_structured_output(RouteDecision)
    result = await structured.ainvoke([SystemMessage(content=ROUTER_PROMPT), *messages])
    return cast(RouteDecision, result)
