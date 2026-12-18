"""Standalone Manager Approval Dashboard for the Ambient Expense Agent."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any

import vertexai
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from google.adk.sessions import VertexAiSessionService
from pydantic import BaseModel, Field
from vertexai import agent_engines

logger = logging.getLogger("submission_frontend")
logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"

_RESOURCE_PATTERN = re.compile(
    r"^projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/reasoningEngines/(?P<engine_id>[^/]+)$"
)


class RuntimeConfig(BaseModel):
    """Resolved Google Cloud and Agent Runtime identifiers."""

    project: str
    location: str
    engine_id: str
    resource_name: str


class ApprovalActionRequest(BaseModel):
    """Payload submitted by a manager to approve or reject a paused expense."""

    interrupt_id: str = Field(..., min_length=1)
    approved: bool
    user_id: str | None = None
    reason: str | None = None
    reviewer_id: str | None = "manager-dashboard"


def get_runtime_config() -> RuntimeConfig:
    """Resolve GCP project, location, and Agent Runtime ID from environment variables."""
    raw_runtime_id = os.getenv("AGENT_RUNTIME_ID", "").strip()
    env_project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    env_location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-east1").strip() or "us-east1"

    if not raw_runtime_id:
        raise HTTPException(
            status_code=500,
            detail="AGENT_RUNTIME_ID environment variable is not set.",
        )

    match = _RESOURCE_PATTERN.match(raw_runtime_id)
    if match:
        parsed_project = match.group("project")
        location = match.group("location")
        engine_id = match.group("engine_id")
        project = env_project or parsed_project
        resource_name = raw_runtime_id
    else:
        if not env_project:
            raise HTTPException(
                status_code=500,
                detail=(
                    "GOOGLE_CLOUD_PROJECT environment variable is required when "
                    "AGENT_RUNTIME_ID is a bare engine ID."
                ),
            )
        project = env_project
        location = env_location
        engine_id = raw_runtime_id
        resource_name = (
            f"projects/{project}/locations/{location}/reasoningEngines/{engine_id}"
        )

    return RuntimeConfig(
        project=project,
        location=location,
        engine_id=engine_id,
        resource_name=resource_name,
    )


def _extract_pending_interrupts(session: Any) -> list[dict[str, Any]]:
    """Find unresolved adk_request_input calls in a session's event history."""
    pending_calls: dict[str, dict[str, Any]] = {}
    resolved_ids: set[str] = set()

    for event in getattr(session, "events", None) or []:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc and getattr(fc, "name", None) == "adk_request_input":
                args = dict(getattr(fc, "args", None) or {})
                interrupt_id = (
                    getattr(fc, "id", None)
                    or args.get("interruptId")
                    or args.get("interrupt_id")
                )
                if not interrupt_id:
                    continue
                payload = args.get("payload") if isinstance(args.get("payload"), dict) else {}
                pending_calls[str(interrupt_id)] = {
                    "session_id": session.id,
                    "user_id": getattr(session, "user_id", None),
                    "interrupt_id": str(interrupt_id),
                    "message": args.get("message", ""),
                    "expense": payload.get("expense") if isinstance(payload.get("expense"), dict) else payload,
                    "review": payload.get("review") if isinstance(payload.get("review"), dict) else {},
                    "attempt": payload.get("attempt", 1),
                    "last_update_time": getattr(session, "last_update_time", None),
                }

            fr = getattr(part, "function_response", None)
            if fr and getattr(fr, "name", None) == "adk_request_input":
                resp_id = getattr(fr, "id", None)
                if resp_id:
                    resolved_ids.add(str(resp_id))

    return [
        item for interrupt_id, item in pending_calls.items() if interrupt_id not in resolved_ids
    ]


def _resume_session_sync(
    cfg: RuntimeConfig,
    session_id: str,
    user_id: str,
    resume_message: dict[str, Any],
) -> list[dict[str, Any]]:
    """Synchronously stream the resumed session on Vertex AI Agent Runtime."""
    vertexai.init(project=cfg.project, location=cfg.location)
    remote_agent = agent_engines.get(cfg.resource_name)

    events: list[dict[str, Any]] = []
    for chunk in remote_agent.stream_query(
        user_id=user_id,
        session_id=session_id,
        message=resume_message,
    ):
        if isinstance(chunk, dict):
            events.append(chunk)
        else:
            events.append({"raw": str(chunk)})
    return events


def _extract_compliance_review(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Pull final text messages and structured expense_decision from streamed events."""
    messages: list[str] = []
    decision: dict[str, Any] | None = None

    for ev in events:
        content = ev.get("content")
        if isinstance(content, dict):
            for part in content.get("parts") or []:
                if isinstance(part, dict) and part.get("text"):
                    messages.append(str(part["text"]))

        output = ev.get("output")
        if isinstance(output, dict) and "status" in output and "expense_id" in output:
            decision = output

        actions = ev.get("actions")
        if isinstance(actions, dict):
            state_delta = actions.get("stateDelta") or actions.get("state_delta")
            if isinstance(state_delta, dict) and isinstance(
                state_delta.get("expense_decision"), dict
            ):
                decision = state_delta["expense_decision"]

    return {
        "final_message": "\n\n".join(messages).strip(),
        "decision": decision,
    }


app = FastAPI(
    title="Ambient Expense Agent — Manager Approval Dashboard",
    version="0.1.0",
)


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    """Serve the interactive glassmorphism Manager Approval Dashboard."""
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=500, detail="Dashboard UI file not found.")
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/pending")
async def get_pending_approvals() -> dict[str, Any]:
    """List sessions via VertexAiSessionService and return unresolved approval interrupts."""
    cfg = get_runtime_config()
    session_service = VertexAiSessionService(
        project=cfg.project,
        location=cfg.location,
        agent_engine_id=cfg.engine_id,
    )

    try:
        list_resp = await session_service.list_sessions(app_name=cfg.engine_id)
    except Exception as exc:
        logger.exception("Failed to list sessions from VertexAiSessionService")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to list Agent Runtime sessions: {exc}",
        ) from exc

    sessions = getattr(list_resp, "sessions", None) or []

    async def _fetch_session_pending(session_summary: Any) -> list[dict[str, Any]]:
        try:
            full_session = await session_service.get_session(
                app_name=cfg.engine_id,
                user_id=session_summary.user_id,
                session_id=session_summary.id,
            )
            if not full_session:
                return []
            return _extract_pending_interrupts(full_session)
        except Exception as exc:
            logger.warning(
                "Skipping session %s due to fetch error: %s",
                getattr(session_summary, "id", "unknown"),
                exc,
            )
            return []

    results = await asyncio.gather(*(_fetch_session_pending(s) for s in sessions))
    pending = [item for group in results for item in group]
    pending.sort(key=lambda item: item.get("last_update_time") or 0, reverse=True)

    return {
        "project": cfg.project,
        "location": cfg.location,
        "engine_id": cfg.engine_id,
        "count": len(pending),
        "pending": pending,
    }


@app.post("/api/action/{session_id}")
async def submit_approval_action(
    session_id: str,
    body: ApprovalActionRequest,
) -> dict[str, Any]:
    """Resume a paused Agent Runtime session with the manager's approval or rejection."""
    cfg = get_runtime_config()

    response_payload: dict[str, Any] = {
        "approved": body.approved,
        "decision": "approve" if body.approved else "reject",
    }
    if body.reason and body.reason.strip():
        response_payload["reason"] = body.reason.strip()
    if body.reviewer_id and body.reviewer_id.strip():
        response_payload["reviewer_id"] = body.reviewer_id.strip()

    # Pass the resume payload directly as the dict value of `message` to avoid
    # duplicate parameter errors on the ADK runner.
    resume_message: dict[str, Any] = {
        "role": "user",
        "parts": [
            {
                "function_response": {
                    "id": body.interrupt_id,
                    "name": "adk_request_input",
                    "response": response_payload,
                }
            }
        ],
    }

    effective_user_id = (body.user_id or "").strip() or "default-user"

    try:
        events = await asyncio.to_thread(
            _resume_session_sync,
            cfg,
            session_id,
            effective_user_id,
            resume_message,
        )
    except Exception as exc:
        logger.exception("Failed to resume session %s", session_id)
        raise HTTPException(
            status_code=502,
            detail=f"Failed to resume Agent Runtime session {session_id}: {exc}",
        ) from exc

    if not events:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Agent Runtime returned an empty stream for session {session_id} "
                f"(user_id={effective_user_id}). Check Agent Runtime logs for details."
            ),
        )

    summary = _extract_compliance_review(events)
    return {
        "ok": True,
        "session_id": session_id,
        "user_id": effective_user_id,
        "interrupt_id": body.interrupt_id,
        "approved": body.approved,
        "final_message": summary["final_message"],
        "decision": summary["decision"],
        "events": events,
    }
