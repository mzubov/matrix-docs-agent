"""`assess_evidence` — deterministic whole-request evidence judgement.

Aggregates the per-subtask retrieval assessments into one routing decision:
whether the collected evidence can support a complete answer, a partial one with
an explicit limitation, or none at all.
"""

from __future__ import annotations

from matrix_docs_agent.agent.schemas import EvidenceAssessment, TaskPlan
from matrix_docs_agent.rag.models import RetrievalAssessment


def assess_evidence(plan: TaskPlan, assessments: list[RetrievalAssessment]) -> EvidenceAssessment:
    """Fold per-task assessments into a `complete` / `partial` / `insufficient` verdict.

    - All *required* tasks strong -> ``complete``.
    - Otherwise, if any useful evidence exists (any strong or weak task) -> ``partial``.
    - No usable evidence at all -> ``insufficient``.
    """
    by_id = {a.task_id: a for a in assessments}

    def status_of(task_id: str) -> str:
        found = by_id.get(task_id)
        return found.status if found is not None else "missing"

    missing = [task.id for task in plan.tasks if status_of(task.id) == "missing"]
    weak = [task.id for task in plan.tasks if status_of(task.id) == "weak"]
    required = [task for task in plan.tasks if task.required]
    any_useful = any(a.status in ("strong", "weak") for a in assessments)

    if required and all(status_of(task.id) == "strong" for task in required):
        status = "complete"
    elif any_useful:
        status = "partial"
    else:
        status = "insufficient"

    return EvidenceAssessment(status=status, missing_task_ids=missing, weak_task_ids=weak)
