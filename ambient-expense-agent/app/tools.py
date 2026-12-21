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

"""Local in-memory mock tools for recording and looking up expense decisions."""

from typing import Any

from pydantic import ValidationError

from .models import ExpenseDecision

_EXPENSE_STORE: dict[str, dict[str, Any]] = {}


def clear_expense_store() -> None:
    """Clear all recorded decisions from the local in-memory mock store."""
    _EXPENSE_STORE.clear()


def record_expense_decision(decision: dict[str, Any]) -> dict[str, Any]:
    """Save an expense decision in the local in-memory mock store.

    Args:
        decision: Dictionary matching the ``ExpenseDecision`` schema.

    Returns:
        ``{"ok": True, "decision": ...}`` on success, or
        ``{"ok": False, "error": ...}`` if the payload is invalid.
    """
    if not isinstance(decision, dict):
        return {
            "ok": False,
            "error": "Invalid decision payload: expected a JSON object.",
            "recovery": "Pass a dictionary containing expense_id, status ('approved'|'rejected'|'invalid'), reason, and reviewed_by.",
        }
    try:
        validated = ExpenseDecision.model_validate(decision)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc']) or 'input'}: {err['msg']}"
            for err in exc.errors()
        )
        return {
            "ok": False,
            "error": f"Invalid decision payload: {details}",
            "recovery": "Fix the invalid or missing ExpenseDecision fields and retry record_expense_decision.",
        }

    stored = validated.model_dump()
    _EXPENSE_STORE[validated.expense_id] = stored
    return {"ok": True, "decision": dict(stored)}


def get_expense_decision(expense_id: str) -> dict[str, Any]:
    """Look up a previously recorded expense decision by ID.

    Args:
        expense_id: The unique expense claim identifier.

    Returns:
        ``{"ok": True, "decision": ...}`` when found, or
        ``{"ok": False, "error": ...}`` on invalid input or missing record.
    """
    if not isinstance(expense_id, str) or not expense_id.strip():
        return {
            "ok": False,
            "error": "expense_id is required",
            "recovery": "Provide a non-empty expense_id string (for example, 'EXP-1001') and retry get_expense_decision.",
        }

    key = expense_id.strip()
    stored = _EXPENSE_STORE.get(key)
    if stored is None:
        return {
            "ok": False,
            "error": f"No decision found for expense_id '{key}'",
            "recovery": "Verify the expense_id or submit the claim through the workflow before querying its decision.",
        }

    return {"ok": True, "decision": dict(stored)}
