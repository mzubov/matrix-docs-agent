"""`decompose_request` — LLM structured decomposition into retrieval subtasks."""

from __future__ import annotations

from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, SystemMessage

from matrix_docs_agent.agent.prompts import DECOMPOSE_PROMPT
from matrix_docs_agent.agent.schemas import RagTask, RouteDecision, TaskPlan


def _ensure_ids(plan: TaskPlan) -> TaskPlan:
    """Guarantee stable, unique task ids even if the model omitted or clashed."""
    seen: set[str] = set()
    tasks: list[RagTask] = []
    for index, task in enumerate(plan.tasks, start=1):
        task_id = task.id.strip() if task.id else ""
        if not task_id or task_id in seen:
            task_id = f"t{index}"
        seen.add(task_id)
        tasks.append(task.model_copy(update={"id": task_id}))
    return TaskPlan(tasks=tasks)


def _seed_hints(plan: TaskPlan, route: RouteDecision) -> TaskPlan:
    """Fall back to the router's hints when a task left them unset."""
    tasks = [
        task.model_copy(
            update={
                "corpus_hint": task.corpus_hint or route.corpus_hint,
                "api_family_hint": task.api_family_hint or route.api_family_hint,
            }
        )
        for task in plan.tasks
    ]
    return TaskPlan(tasks=tasks)


async def decompose(
    model: BaseChatModel, route: RouteDecision, messages: list[AnyMessage]
) -> TaskPlan:
    """Produce the (usually small) set of independent retrieval subtasks."""
    structured = model.with_structured_output(TaskPlan)
    result = cast(
        TaskPlan, await structured.ainvoke([SystemMessage(content=DECOMPOSE_PROMPT), *messages])
    )
    return _seed_hints(_ensure_ids(result), route)
