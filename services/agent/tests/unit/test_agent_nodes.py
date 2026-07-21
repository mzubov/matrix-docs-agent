"""Unit tests for the individual workflow node helpers."""

from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from matrix_docs_agent.agent.assessment import assess_evidence
from matrix_docs_agent.agent.planning import decompose
from matrix_docs_agent.agent.routing import classify_route
from matrix_docs_agent.agent.schemas import RagTask, RouteDecision, TaskPlan
from matrix_docs_agent.agent.synthesis import (
    assign_evidence_ids,
    build_synthesis_messages,
    render_evidence_block,
    sources_from_evidence,
)
from matrix_docs_agent.agent.verification import verify_citations
from matrix_docs_agent.rag.models import EvidenceChunk, RetrievalAssessment


def _assessment(task_id: str, status: str) -> RetrievalAssessment:
    return RetrievalAssessment(task_id=task_id, status=status)  # type: ignore[arg-type]


# --- routing / planning (structured LLM calls) -------------------------------


async def test_classify_route_returns_structured_decision(
    make_agent_model: Callable[..., BaseChatModel],
) -> None:
    model = make_agent_model(route_decision=RouteDecision(intent="live_api_request"))
    decision = await classify_route(model, [HumanMessage(content="call /versions")])
    assert decision.intent == "live_api_request"


async def test_decompose_assigns_ids_and_seeds_hints(
    make_agent_model: Callable[..., BaseChatModel],
) -> None:
    plan = TaskPlan(tasks=[RagTask(id="", objective="join"), RagTask(id="", objective="encrypt")])
    model = make_agent_model(task_plan=plan)
    route = RouteDecision(intent="matrix_question", corpus_hint="core")

    result = await decompose(model, route, [HumanMessage(content="join encrypted room")])

    assert [t.id for t in result.tasks] == ["t1", "t2"]  # blank ids filled, unique
    assert all(t.corpus_hint == "core" for t in result.tasks)  # router hint seeded


# --- assessment (deterministic) ----------------------------------------------


def test_assess_complete_when_all_required_strong() -> None:
    plan = TaskPlan(tasks=[RagTask(id="a", objective="x"), RagTask(id="b", objective="y")])
    verdict = assess_evidence(plan, [_assessment("a", "strong"), _assessment("b", "strong")])
    assert verdict.status == "complete"


def test_assess_partial_when_some_weak() -> None:
    plan = TaskPlan(tasks=[RagTask(id="a", objective="x"), RagTask(id="b", objective="y")])
    verdict = assess_evidence(plan, [_assessment("a", "strong"), _assessment("b", "weak")])
    assert verdict.status == "partial"
    assert verdict.weak_task_ids == ["b"]


def test_assess_insufficient_when_nothing_useful() -> None:
    plan = TaskPlan(tasks=[RagTask(id="a", objective="x")])
    verdict = assess_evidence(plan, [_assessment("a", "missing")])
    assert verdict.status == "insufficient"
    assert verdict.missing_task_ids == ["a"]


def test_assess_optional_missing_does_not_block_complete() -> None:
    plan = TaskPlan(
        tasks=[RagTask(id="a", objective="x"), RagTask(id="b", objective="y", required=False)]
    )
    verdict = assess_evidence(plan, [_assessment("a", "strong"), _assessment("b", "missing")])
    assert verdict.status == "complete"


# --- synthesis ---------------------------------------------------------------


def test_assign_evidence_ids_is_sequential() -> None:
    ided = assign_evidence_ids([_ev("a"), _ev("b")])
    assert [e.evidence_id for e in ided] == ["E1", "E2"]


def test_render_and_build_messages_include_evidence() -> None:
    ided = assign_evidence_ids([_ev("A homeserver federates.")])
    block = render_evidence_block(ided)
    assert "[E1]" in block and "federates" in block

    messages = build_synthesis_messages(
        [HumanMessage(content="what is it?")], ided, guidance="Answer."
    )
    assert "[E1]" in messages[0].text
    assert isinstance(messages[-1], HumanMessage)


def test_build_messages_without_evidence_notes_absence() -> None:
    messages = build_synthesis_messages([HumanMessage(content="hi")], [], guidance="Be brief.")
    assert "No specification evidence" in messages[0].text


def test_sources_deduplicate_by_section() -> None:
    e1 = _ev("x", section="Homeserver", url="u1")
    e2 = _ev("y", section="Homeserver", url="u1")  # same section+url -> one source
    e3 = _ev("z", section="Rooms", url="u2")
    sources = sources_from_evidence([e1, e2, e3])
    assert len(sources) == 2
    assert {s.section for s in sources} == {"Homeserver", "Rooms"}


# --- verification (deterministic) --------------------------------------------


def test_verify_passes_with_valid_citations() -> None:
    evidence = assign_evidence_ids([_ev("a"), _ev("b")])
    check = verify_citations("A claim about Matrix protocol behaviour here. [E1][E2]", evidence)
    assert check.passed is True
    assert check.unknown_ids == []
    assert check.unused_evidence_ids == []


def test_verify_flags_unknown_id() -> None:
    evidence = assign_evidence_ids([_ev("a")])
    check = verify_citations("Some claim. [E9]", evidence)
    assert check.passed is False
    assert check.unknown_ids == ["E9"]


def test_verify_flags_malformed_citation() -> None:
    evidence = assign_evidence_ids([_ev("a")])
    check = verify_citations("Some claim. [E]", evidence)
    assert check.passed is False
    assert "E" in check.malformed_citations


def test_verify_ignores_markdown_links() -> None:
    evidence = assign_evidence_ids([_ev("a")])
    check = verify_citations("See [the docs](https://x) for details. [E1]", evidence)
    assert check.passed is True
    assert check.malformed_citations == []


def test_verify_warns_on_uncited_factual_paragraph() -> None:
    evidence = assign_evidence_ids([_ev("a")])
    long_uncited = "This is a fairly long factual paragraph about the Matrix protocol with no citation at all here."
    check = verify_citations(long_uncited, evidence)
    assert check.uncited_factual_paragraphs == [0]
    assert any("could not be linked" in w for w in check.warnings)
    # Missing citations are warnings, not hard failures.
    assert check.passed is True


def test_verify_reports_unused_evidence() -> None:
    evidence = assign_evidence_ids([_ev("a"), _ev("b")])
    check = verify_citations("A claim about the protocol here. [E1]", evidence)
    assert check.unused_evidence_ids == ["E2"]


def _ev(
    text: str, *, section: str = "Homeserver", url: str = "https://spec.matrix.org/#x"
) -> EvidenceChunk:
    return EvidenceChunk(
        text=text, title=section, heading_path=[section], source_url=url, score=0.9, corpus="core"
    )
