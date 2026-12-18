# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the ambient expense ADK 2.0 graph workflow and tools."""

import json
from collections.abc import AsyncGenerator
from typing import Any

import google.adk
import pytest
from google.adk.events import Event
from google.adk.models import Gemini, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import app, review_agent, root_agent
from app.models import ReviewSummary
from app.tools import (
    clear_expense_store,
    get_expense_decision,
    record_expense_decision,
)


@pytest.fixture(autouse=True)
def _reset_store() -> None:
    clear_expense_store()


def _make_claim(**overrides: Any) -> dict[str, Any]:
    claim: dict[str, Any] = {
        "expense_id": "EXP-100",
        "employee_id": "emp-42",
        "amount": 48.50,
        "currency": "USD",
        "category": "meals",
        "merchant": "Blue Bottle Coffee",
        "description": "Team coffee during sprint planning",
    }
    claim.update(overrides)
    return claim


def _text_message(payload: dict[str, Any] | str) -> types.Content:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def _resume_message(interrupt_id: str, payload: Any) -> types.Content:
    result = payload if isinstance(payload, str) else json.dumps(payload)
    return types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=interrupt_id,
                    name="adk_request_input",
                    response={"result": result},
                )
            )
        ],
    )


def _find_request_inputs(events: list[Event]) -> list[types.FunctionCall]:
    calls: list[types.FunctionCall] = []
    for event in events:
        if not event.content or not event.content.parts:
            continue
        for part in event.content.parts:
            if part.function_call and part.function_call.name == "adk_request_input":
                calls.append(part.function_call)
    return calls


def _find_decision_output(events: list[Event]) -> dict[str, Any] | None:
    for event in reversed(events):
        if isinstance(event.output, dict) and "status" in event.output:
            return event.output
    return None


def _collect_text(events: list[Event]) -> str:
    chunks: list[str] = []
    for event in events:
        if not event.content or not event.content.parts:
            continue
        for part in event.content.parts:
            if part.text:
                chunks.append(part.text)
    return "\n".join(chunks)


def _patch_fake_review_llm(
    monkeypatch: pytest.MonkeyPatch,
    summary_payload: dict[str, Any] | None = None,
) -> list[Any]:
    """Stub Gemini.generate_content_async so review_agent runs without API credentials."""
    calls: list[Any] = []
    payload = summary_payload or {
        "summary": "Flagged claim requiring manager review.",
        "observations": ["Amount meets or exceeds the $100 review threshold."],
        "recommendation": "approve",
    }
    response_text = json.dumps(payload)

    async def _fake_generate(
        self: Any, llm_request: Any, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        calls.append(llm_request)
        yield LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part.from_text(text=response_text)]
            ),
            turn_complete=True,
        )

    monkeypatch.setattr(Gemini, "generate_content_async", _fake_generate)
    return calls


def test_app_and_workflow_wiring() -> None:
    """Verify ADK 2.x version, App config, root agent name, and graph nodes."""
    major = int(google.adk.__version__.split(".")[0])
    assert major >= 2
    assert app.name == "app"
    assert app.root_agent is root_agent
    assert app.resumability_config is not None
    assert app.resumability_config.is_resumable is True
    assert root_agent.name == "ambient_expense_agent"
    assert review_agent.name == "review_agent"
    assert review_agent.output_schema is ReviewSummary

    node_names = {n.name for n in root_agent.graph.nodes}
    assert {
        "validate_and_route",
        "auto_approve",
        "review_agent",
        "request_approval",
        "process_decision",
        "reject_invalid",
    }.issubset(node_names)


@pytest.mark.asyncio
async def test_auto_approve_under_threshold_no_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claims strictly under $100 auto-approve with zero LLM calls and no pause."""
    llm_calls = _patch_fake_review_llm(monkeypatch)
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name="app", user_id="u1")

    events = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_text_message(_make_claim(expense_id="EXP-101", amount=48.50)),
        )
    ]

    assert llm_calls == []
    assert _find_request_inputs(events) == []

    decision = _find_decision_output(events)
    assert decision is not None
    assert decision["expense_id"] == "EXP-101"
    assert decision["status"] == "approved"
    assert decision["reviewed_by"] == "system"
    assert decision["amount"] == 48.50
    assert "EXP-101" in _collect_text(events)

    stored = get_expense_decision("EXP-101")
    assert stored["ok"] is True
    assert stored["decision"]["status"] == "approved"


@pytest.mark.asyncio
async def test_boundary_100_triggers_review_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claims of exactly $100.00 route to review_agent and pause via RequestInput."""
    llm_calls = _patch_fake_review_llm(monkeypatch)
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name="app", user_id="u1")

    events = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_text_message(
                _make_claim(
                    expense_id="EXP-102",
                    amount=100.00,
                    category="software",
                    merchant="Figma",
                    description="Monthly seat renewal",
                )
            ),
        )
    ]

    assert len(llm_calls) == 1
    requests = _find_request_inputs(events)
    assert len(requests) == 1
    assert requests[0].id == "approve_EXP-102"
    assert get_expense_decision("EXP-102")["ok"] is False


@pytest.mark.asyncio
async def test_review_pause_and_approve_on_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claims >= $100 pause and record approval with manager reason on resume."""
    _patch_fake_review_llm(
        monkeypatch,
        {
            "summary": "Delta flight change fee of $325.00 for client visit.",
            "observations": ["No receipt URL attached."],
            "recommendation": "approve",
        },
    )
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name="app", user_id="u1")

    pause_events = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_text_message(
                _make_claim(
                    expense_id="EXP-103",
                    employee_id="emp-07",
                    amount=325.00,
                    category="travel",
                    merchant="Delta Air Lines",
                    description="Round-trip flight change fee for client visit",
                )
            ),
        )
    ]
    requests = _find_request_inputs(pause_events)
    assert len(requests) == 1
    assert requests[0].id == "approve_EXP-103"

    resume_events = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_resume_message(
                "approve_EXP-103",
                {
                    "decision": "approve",
                    "reason": "Approved for client visit",
                    "reviewer_id": "mgr-1",
                },
            ),
        )
    ]

    decision = _find_decision_output(resume_events)
    assert decision is not None
    assert decision["expense_id"] == "EXP-103"
    assert decision["status"] == "approved"
    assert decision["reason"] == "Approved for client visit"
    assert decision["reviewed_by"] == "mgr-1"
    assert "Delta flight change fee" in (decision["review_summary"] or "")
    assert "APPROVED" in _collect_text(resume_events)

    stored = get_expense_decision("EXP-103")
    assert stored["ok"] is True
    assert stored["decision"]["status"] == "approved"


@pytest.mark.asyncio
async def test_review_pause_and_reject_on_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claims >= $100 record rejection with manager reason on resume."""
    _patch_fake_review_llm(monkeypatch)
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name="app", user_id="u1")

    pause_events = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_text_message(
                _make_claim(
                    expense_id="EXP-104",
                    employee_id="emp-07",
                    amount=250.00,
                    category="equipment",
                    merchant="AudioStore",
                    description="Noise-canceling headphones",
                )
            ),
        )
    ]
    assert len(_find_request_inputs(pause_events)) == 1

    resume_events = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_resume_message(
                "approve_EXP-104",
                {
                    "decision": "reject",
                    "reason": "Please request via IT hardware portal",
                },
            ),
        )
    ]

    decision = _find_decision_output(resume_events)
    assert decision is not None
    assert decision["status"] == "rejected"
    assert decision["reason"] == "Please request via IT hardware portal"
    assert decision["reviewed_by"] == "human_reviewer"
    assert get_expense_decision("EXP-104")["decision"]["status"] == "rejected"


@pytest.mark.asyncio
async def test_invalid_resume_input_reprompts_without_approving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid resume reply must not approve; it re-prompts with a new interrupt_id."""
    _patch_fake_review_llm(monkeypatch)
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name="app", user_id="u1")

    first = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_text_message(_make_claim(expense_id="EXP-106", amount=180.00)),
        )
    ]
    assert [c.id for c in _find_request_inputs(first)] == ["approve_EXP-106"]

    bad_resume = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_resume_message("approve_EXP-106", {"decision": "maybe"}),
        )
    ]
    assert get_expense_decision("EXP-106")["ok"] is False
    assert _find_decision_output(bad_resume) is None
    assert [c.id for c in _find_request_inputs(bad_resume)] == ["approve_EXP-106_1"]

    good_resume = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_resume_message("approve_EXP-106_1", {"decision": "approve"}),
        )
    ]
    decision = _find_decision_output(good_resume)
    assert decision is not None
    assert decision["status"] == "approved"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_payload", "expected_snippet"),
    [
        ("not-json", "Malformed JSON"),
        ("", "Empty expense payload"),
        (
            _make_claim(expense_id="EXP-105", amount=-15.00),
            "amount",
        ),
        (
            _make_claim(expense_id="EXP-107", amount=0),
            "amount",
        ),
        (
            {"expense_id": "EXP-108", "amount": 25.0},
            "employee_id",
        ),
    ],
)
async def test_invalid_claims_return_invalid_without_llm(
    monkeypatch: pytest.MonkeyPatch,
    raw_payload: dict[str, Any] | str,
    expected_snippet: str,
) -> None:
    """Malformed or incomplete claims route to reject_invalid with zero LLM calls."""
    llm_calls = _patch_fake_review_llm(monkeypatch)
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name="app", user_id="u1")

    events = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=_text_message(raw_payload),
        )
    ]

    assert llm_calls == []
    assert _find_request_inputs(events) == []
    decision = _find_decision_output(events)
    assert decision is not None
    assert decision["status"] == "invalid"
    assert decision["reviewed_by"] == "validation"
    assert expected_snippet in decision["reason"]


@pytest.mark.asyncio
async def test_multiple_claims_do_not_collide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Processing an auto-approved claim and a flagged claim keeps state isolated."""
    _patch_fake_review_llm(monkeypatch)
    runner = InMemoryRunner(app=app)

    s1 = await runner.session_service.create_session(app_name="app", user_id="u1")
    e1 = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=s1.id,
            new_message=_text_message(_make_claim(expense_id="EXP-201", amount=25.00)),
        )
    ]
    assert _find_request_inputs(e1) == []
    assert _find_decision_output(e1)["status"] == "approved"

    s2 = await runner.session_service.create_session(app_name="app", user_id="u1")
    e2 = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=s2.id,
            new_message=_text_message(_make_claim(expense_id="EXP-202", amount=150.00)),
        )
    ]
    assert [c.id for c in _find_request_inputs(e2)] == ["approve_EXP-202"]

    e2_resumed = [
        e
        async for e in runner.run_async(
            user_id="u1",
            session_id=s2.id,
            new_message=_resume_message(
                "approve_EXP-202", {"decision": "reject", "reason": "Duplicate"}
            ),
        )
    ]
    assert _find_decision_output(e2_resumed)["status"] == "rejected"

    assert get_expense_decision("EXP-201")["decision"]["status"] == "approved"
    assert get_expense_decision("EXP-202")["decision"]["status"] == "rejected"


def test_tool_failure_cases_and_round_trip() -> None:
    """Tools return structured error dicts instead of raising exceptions."""
    assert record_expense_decision("bad")["ok"] is False  # type: ignore[arg-type]
    assert record_expense_decision({"status": "approved"})["ok"] is False
    assert (
        record_expense_decision(
            {
                "expense_id": "   ",
                "status": "approved",
                "reason": "ok",
                "reviewed_by": "system",
            }
        )["ok"]
        is False
    )
    assert (
        record_expense_decision(
            {
                "expense_id": "EXP-1",
                "status": "pending",
                "reason": "ok",
                "reviewed_by": "system",
            }
        )["ok"]
        is False
    )

    assert get_expense_decision("")["ok"] is False
    assert get_expense_decision("   ")["ok"] is False
    missing = get_expense_decision("EXP-DOES-NOT-EXIST")
    assert missing["ok"] is False
    assert "EXP-DOES-NOT-EXIST" in missing["error"]

    saved = record_expense_decision(
        {
            "expense_id": "EXP-300",
            "amount": 12.0,
            "currency": "USD",
            "status": "approved",
            "reason": "Auto-approved",
            "reviewed_by": "system",
        }
    )
    assert saved["ok"] is True
    fetched = get_expense_decision("EXP-300")
    assert fetched["ok"] is True
    assert fetched["decision"]["amount"] == 12.0
