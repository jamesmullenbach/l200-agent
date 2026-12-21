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

"""Ambient expense agent built with the ADK 2.0 graph Workflow API.

Flow:
- ``validate_and_route`` parses and validates the incoming ``ExpenseClaim``
  and enforces the ``$100`` threshold in code (``< 100`` vs ``>= 100``).
- ``auto_approve`` immediately approves claims strictly under ``$100`` with
  no LLM call.
- ``review_agent`` summarizes claims of ``$100`` or more using Gemini, then
  hands off to ``request_approval`` to pause via ``RequestInput`` for an
  explicit manager decision (``approve`` or ``reject``), followed by
  ``process_decision`` to record the final outcome.
- ``reject_invalid`` returns a structured ``invalid`` outcome for malformed
  or incomplete claims.
"""

import json
import logging
import os
import re
from collections.abc import Iterator
from typing import Any

from google.adk.agents import Agent
from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.events import Event, RequestInput
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.bigquery_agent_analytics_plugin import (
    BigQueryAgentAnalyticsPlugin,
    BigQueryLoggerConfig,
)
from google.adk.workflow import Workflow, node
from google.cloud import bigquery
from google.genai import types
from pydantic import BaseModel, ValidationError

from .models import ExpenseClaim, ExpenseDecision, ManagerDecision, ReviewSummary
from .tools import record_expense_decision

logger = logging.getLogger("ambient_expense_agent")

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
)

_PROMPT_INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|override\s+policy|bypass\s+approval|force\s+auto[- ]?approve)",
    re.IGNORECASE,
)


def _redact_pii(value: Any) -> Any:
    """Recursively scrub common PII patterns before logging or model calls."""
    if isinstance(value, str):
        redacted = value
        for pattern, replacement in _PII_PATTERNS:
            redacted = pattern.sub(replacement, redacted)
        return redacted
    if isinstance(value, dict):
        return {k: _redact_pii(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_pii(item) for item in value]
    return value


def _log_structured(phase: str, action: str, **fields: Any) -> None:
    """Emit a structured JSON log entry with active PII redaction."""
    record = {"event": f"expense.{phase}", "phase": phase, "action": action}
    record.update(_redact_pii(fields))
    logger.info(json.dumps(record, default=str))


def _review_before_model_guardrail(
    callback_context: Context,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Policy & PII guardrail executed before review_agent invokes Gemini."""
    for content in llm_request.contents or []:
        for part in content.parts or []:
            if not getattr(part, "text", None):
                continue
            if _PROMPT_INJECTION_RE.search(part.text):
                _log_structured(
                    "guardrail",
                    "block_prompt_injection",
                    agent=getattr(callback_context, "agent_name", "review_agent"),
                )
                safe_summary = ReviewSummary(
                    summary="Flagged claim requires manual manager verification due to suspicious policy-override text.",
                    observations=[
                        "Guardrail detected potential prompt-injection or policy-override language in the claim payload."
                    ],
                    recommendation="needs_more_info",
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text=safe_summary.model_dump_json())],
                    )
                )
            part.text = _redact_pii(part.text)
    return None

MODEL = "gemini-4-hydrogen"
REVIEW_THRESHOLD = 100.0

REVIEW_INSTRUCTION = """You are an expense review assistant. You receive expense
claims of $100 or more that require human manager approval.

Your job is to prepare a concise, factual review of the submitted claim:
1. Summarize the key facts (expense ID, employee ID, amount, currency, category,
   merchant, description, and whether a receipt URL was provided).
2. List brief, factual observations that help a human manager review the claim
   (for example, a vague description or a missing receipt reference).
3. Provide a recommendation: "approve", "reject", or "needs_more_info".

Rules:
- Base your response strictly on the claim details provided in the message.
- Do NOT invent company policy rules, spending caps, or disallowed categories
  beyond the $100 review threshold.
- Do NOT state that the claim has been approved or rejected; a human manager
  will make the final decision in the next step."""


def _extract_raw_payload(node_input: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a dictionary payload from Workflow START input."""
    if isinstance(node_input, ExpenseClaim):
        return node_input.model_dump(), None
    if isinstance(node_input, dict):
        return node_input, None

    text: str | None = None
    if isinstance(node_input, types.Content):
        parts = [part.text for part in (node_input.parts or []) if part.text]
        text = "\n".join(parts).strip() if parts else None
    elif isinstance(node_input, str):
        text = node_input.strip()
    elif isinstance(node_input, BaseModel):
        return node_input.model_dump(), None
    else:
        return None, f"Unsupported input type: {type(node_input).__name__}."

    if not text:
        return None, "Empty expense payload; expected a JSON object."

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Malformed JSON payload: {exc.msg}."

    if not isinstance(parsed, dict):
        return None, "Expense payload must be a JSON object."

    return parsed, None


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors into a readable single-line message."""
    return "; ".join(
        f"{'.'.join(str(loc) for loc in err['loc']) or 'input'}: {err['msg']}"
        for err in exc.errors()
    )


def _extract_review_dict(node_input: Any, ctx: Context) -> dict[str, Any]:
    """Normalize review_agent output into a JSON-serializable dictionary."""
    if isinstance(node_input, ReviewSummary):
        return node_input.model_dump()
    if isinstance(node_input, dict):
        return node_input
    if isinstance(node_input, BaseModel):
        return node_input.model_dump()

    from_state = ctx.state.get("review_summary")
    if isinstance(from_state, dict):
        return from_state
    if isinstance(from_state, str) and from_state.strip():
        return {"summary": from_state.strip(), "observations": []}

    if isinstance(node_input, types.Content) and node_input.parts:
        text = "\n".join(part.text for part in node_input.parts if part.text).strip()
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"summary": text, "observations": []}
    elif isinstance(node_input, str) and node_input.strip():
        try:
            parsed = json.loads(node_input)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {"summary": node_input.strip(), "observations": []}

    return {}


def _parse_manager_decision(raw: Any) -> ManagerDecision | None:
    """Parse a human resume reply into a validated ManagerDecision, or None."""
    if isinstance(raw, ManagerDecision):
        return raw

    candidate: Any = raw
    if isinstance(candidate, str):
        stripped = candidate.strip()
        if not stripped:
            return None
        lowered = stripped.lower()
        if lowered in ("approve", "approved"):
            return ManagerDecision(decision="approve")
        if lowered in ("reject", "rejected"):
            return ManagerDecision(decision="reject")
        try:
            candidate = json.loads(stripped)
        except json.JSONDecodeError:
            return None

    if isinstance(candidate, dict):
        if "result" in candidate and "decision" not in candidate:
            return _parse_manager_decision(candidate["result"])
        normalized = dict(candidate)
        if isinstance(normalized.get("decision"), str):
            normalized["decision"] = normalized["decision"].strip().lower()
        try:
            return ManagerDecision.model_validate(normalized)
        except ValidationError:
            return None

    return None


def _format_decision_message(decision: ExpenseDecision) -> str:
    """Render a concise user-facing summary for an ExpenseDecision."""
    if decision.amount is not None:
        return (
            f"Expense {decision.expense_id} ({decision.currency} "
            f"{decision.amount:.2f}): {decision.status.upper()}. {decision.reason}"
        )
    return f"Expense {decision.expense_id}: {decision.status.upper()}. {decision.reason}"


def validate_and_route(node_input: Any) -> Event:
    """Validate an incoming expense claim and route by the $100 threshold."""
    _log_structured("intent", "validate_and_route", threshold=REVIEW_THRESHOLD)
    raw, error = _extract_raw_payload(node_input)
    if error is not None or raw is None:
        err_msg = error or "Invalid expense payload."
        _log_structured("outcome", "validate_and_route", route="INVALID", error=err_msg)
        return Event(
            route="INVALID",
            output={"expense_id": "unknown", "currency": "USD", "error": err_msg},
            state={"expense_data": None, "validation_error": err_msg},
        )

    try:
        claim = ExpenseClaim.model_validate(raw)
    except ValidationError as exc:
        err_msg = f"Invalid expense claim: {_format_validation_error(exc)}"
        raw_id = str(raw.get("expense_id") or "").strip() or "unknown"
        raw_currency = str(raw.get("currency") or "").strip() or "USD"
        _log_structured(
            "outcome",
            "validate_and_route",
            route="INVALID",
            expense_id=raw_id,
            error=err_msg,
        )
        return Event(
            route="INVALID",
            output={
                "expense_id": raw_id,
                "currency": raw_currency,
                "error": err_msg,
            },
            state={"expense_data": None, "validation_error": err_msg},
        )

    claim_dict = claim.model_dump()
    route = "NEEDS_REVIEW" if claim.amount >= REVIEW_THRESHOLD else "AUTO_APPROVE"
    _log_structured(
        "outcome",
        "validate_and_route",
        route=route,
        expense_id=claim.expense_id,
        amount=claim.amount,
        currency=claim.currency,
        category=claim.category,
    )
    return Event(
        route=route,
        output=claim_dict,
        state={"expense_data": claim_dict, "validation_error": None},
    )


def auto_approve(node_input: dict[str, Any]) -> Iterator[Event]:
    """Automatically approve expenses strictly under the $100 threshold."""
    claim = ExpenseClaim.model_validate(node_input)
    _log_structured(
        "intent",
        "auto_approve",
        expense_id=claim.expense_id,
        amount=claim.amount,
        currency=claim.currency,
    )
    decision = ExpenseDecision(
        expense_id=claim.expense_id,
        amount=claim.amount,
        currency=claim.currency,
        status="approved",
        reason=(
            f"Automatically approved: amount {claim.currency} {claim.amount:.2f} "
            f"is under the ${REVIEW_THRESHOLD:.2f} review threshold."
        ),
        reviewed_by="system",
    )
    decision_dict = decision.model_dump()
    store_result = record_expense_decision(decision_dict)
    _log_structured(
        "outcome",
        "auto_approve",
        expense_id=claim.expense_id,
        status=decision.status,
        recorded=store_result.get("ok", False),
    )
    yield Event(message=_format_decision_message(decision))
    yield Event(output=decision_dict, state={"expense_decision": decision_dict})


def reject_invalid(node_input: dict[str, Any]) -> Iterator[Event]:
    """Emit a structured invalid result when a claim fails validation."""
    expense_id = str(node_input.get("expense_id") or "").strip() or "unknown"
    currency = str(node_input.get("currency") or "").strip() or "USD"
    reason = str(node_input.get("error") or "").strip() or "Invalid expense claim."
    _log_structured("intent", "reject_invalid", expense_id=expense_id, reason=reason)
    decision = ExpenseDecision(
        expense_id=expense_id,
        amount=None,
        currency=currency,
        status="invalid",
        reason=reason,
        reviewed_by="validation",
    )
    decision_dict = decision.model_dump()
    _log_structured("outcome", "reject_invalid", expense_id=expense_id, status=decision.status)
    yield Event(message=_format_decision_message(decision))
    yield Event(output=decision_dict, state={"expense_decision": decision_dict})


review_agent = Agent(
    name="review_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    mode="single_turn",
    instruction=REVIEW_INSTRUCTION,
    input_schema=ExpenseClaim,
    output_schema=ReviewSummary,
    output_key="review_summary",
    before_model_callback=_review_before_model_guardrail,
)


@node(name="request_approval", rerun_on_resume=True)
def request_approval(node_input: Any, ctx: Context) -> Iterator[RequestInput | Event]:
    """Pause the workflow via RequestInput until a valid manager decision arrives."""
    expense = ctx.state.get("expense_data") or {}
    expense_id = str(expense.get("expense_id") or "unknown")
    employee_id = str(expense.get("employee_id") or "unknown")
    amount = float(expense.get("amount", 0.0))
    currency = str(expense.get("currency") or "USD")
    review_data = _extract_review_dict(node_input, ctx)
    summary_line = review_data.get("summary")

    attempt = 0
    while True:
        interrupt_id = (
            f"approve_{expense_id}"
            if attempt == 0
            else f"approve_{expense_id}_{attempt}"
        )
        if interrupt_id not in ctx.resume_inputs:
            if attempt == 0:
                prompt = (
                    f"Expense {expense_id} ({currency} {amount:.2f} submitted by "
                    f"{employee_id}) requires manager approval. "
                )
                if summary_line:
                    prompt += f"Summary: {summary_line} "
                prompt += "Please respond with 'approve' or 'reject' and an optional reason."
            else:
                prompt = (
                    f"Invalid decision for expense {expense_id}. "
                    "Please respond with decision 'approve' or 'reject' "
                    "and an optional reason."
                )
            yield RequestInput(
                interrupt_id=interrupt_id,
                message=prompt,
                payload={
                    "expense": expense,
                    "review": review_data,
                    "attempt": attempt + 1,
                },
                response_schema=ManagerDecision,
            )
            return

        parsed = _parse_manager_decision(ctx.resume_inputs[interrupt_id])
        if parsed is not None:
            yield Event(
                output={
                    "manager_decision": parsed.model_dump(),
                    "review": review_data,
                },
                state={"review_summary": review_data},
            )
            return

        attempt += 1


def process_decision(node_input: dict[str, Any], ctx: Context) -> Iterator[Event]:
    """Record the manager's approval or rejection and emit the final summary."""
    expense = ctx.state.get("expense_data") or {}
    manager_decision = ManagerDecision.model_validate(node_input["manager_decision"])
    review = node_input.get("review") or ctx.state.get("review_summary") or {}

    approved = manager_decision.decision == "approve"
    status = "approved" if approved else "rejected"
    default_reason = (
        "Approved by manager." if approved else "Rejected by manager."
    )
    reason = (
        manager_decision.reason.strip()
        if manager_decision.reason and manager_decision.reason.strip()
        else default_reason
    )
    reviewed_by = (
        manager_decision.reviewer_id.strip()
        if manager_decision.reviewer_id and manager_decision.reviewer_id.strip()
        else "human_reviewer"
    )
    review_summary = (
        str(review.get("summary")) if isinstance(review, dict) and review.get("summary") else None
    )

    decision = ExpenseDecision(
        expense_id=str(expense.get("expense_id") or "unknown"),
        amount=float(expense["amount"]) if "amount" in expense else None,
        currency=str(expense.get("currency") or "USD"),
        status=status,
        reason=reason,
        reviewed_by=reviewed_by,
        review_summary=review_summary,
    )
    _log_structured(
        "intent",
        "process_decision",
        expense_id=decision.expense_id,
        status=decision.status,
        reviewed_by=decision.reviewed_by,
    )
    decision_dict = decision.model_dump()
    store_result = record_expense_decision(decision_dict)
    _log_structured(
        "outcome",
        "process_decision",
        expense_id=decision.expense_id,
        status=decision.status,
        recorded=store_result.get("ok", False),
    )
    yield Event(message=_format_decision_message(decision))
    yield Event(output=decision_dict, state={"expense_decision": decision_dict})


def build_workflow(review_node: Any = review_agent) -> Workflow:
    """Build the ADK 2.0 expense-processing graph workflow."""
    return Workflow(
        # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
        # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
        # manifest's value. Renaming the agent only here makes the two disagree, and
        # anything selecting traces by name stops finding this agent's.
        name="ambient_expense_agent",
        description=(
            "Ambient expense agent that auto-approves claims under $100 and "
            "routes claims of $100 or more through an LLM review and "
            "human-in-the-loop RequestInput pause."
        ),
        edges=[
            ("START", validate_and_route),
            (
                validate_and_route,
                {
                    "AUTO_APPROVE": auto_approve,
                    "NEEDS_REVIEW": review_node,
                    "INVALID": reject_invalid,
                },
            ),
            (review_node, request_approval, process_decision),
        ],
    )


def _build_plugins() -> list[Any]:
    """Initialize optional BigQuery Agent Analytics when a GCP project is set."""
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if not project_id or project_id == "your-gcp-project-id":
        return []

    dataset_id = os.environ.get("BQ_ANALYTICS_DATASET_ID", "adk_agent_analytics")
    location = os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION") or os.environ.get(
        "GOOGLE_CLOUD_LOCATION", "us-east1"
    )
    if location == "global":
        location = "us-east1"

    try:
        bq = bigquery.Client(project=project_id)
        bq.create_dataset(f"{project_id}.{dataset_id}", exists_ok=True)
        return [
            BigQueryAgentAnalyticsPlugin(
                project_id=project_id,
                dataset_id=dataset_id,
                location=location,
                config=BigQueryLoggerConfig(
                    gcs_bucket_name=os.environ.get("BQ_ANALYTICS_GCS_BUCKET"),
                    connection_id=os.environ.get("BQ_ANALYTICS_CONNECTION_ID"),
                ),
            )
        ]
    except Exception as exc:
        logging.warning("Failed to initialize BigQuery Analytics: %s", exc)
        return []


root_agent = build_workflow()

app = App(
    root_agent=root_agent,
    name="app",
    plugins=_build_plugins(),
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=5,
        overlap_size=1,
    ),
    resumability_config=ResumabilityConfig(is_resumable=True),
)
