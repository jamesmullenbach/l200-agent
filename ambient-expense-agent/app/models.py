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

"""Pydantic data models for the ambient expense workflow."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ExpenseClaim(BaseModel):
    """Structured incoming employee expense claim."""

    expense_id: str = Field(description="Unique identifier for the expense claim.")
    employee_id: str = Field(description="Identifier of the submitting employee.")
    amount: float = Field(gt=0, description="Expense amount (must be greater than 0).")
    currency: str = Field(default="USD", description="Three-letter currency code.")
    category: str = Field(description="Expense category (e.g. meals, travel, software).")
    merchant: str = Field(description="Merchant or vendor name.")
    description: str = Field(description="Brief description of the expense.")
    receipt_url: str | None = Field(
        default=None, description="Optional URL or reference to the receipt."
    )

    @field_validator(
        "expense_id",
        "employee_id",
        "currency",
        "category",
        "merchant",
        "description",
    )
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty")
        return stripped


class ReviewSummary(BaseModel):
    """Structured summary produced by the LLM review agent for flagged claims."""

    summary: str = Field(description="Concise factual summary of the expense claim.")
    observations: list[str] = Field(
        default_factory=list,
        description="Factual observations to assist the human reviewer.",
    )
    recommendation: Literal["approve", "reject", "needs_more_info"] = Field(
        description="Reviewer recommendation based solely on the claim facts."
    )


class ManagerDecision(BaseModel):
    """Human-in-the-loop resume payload provided by a manager."""

    decision: Literal["approve", "reject"] = Field(
        description="Explicit manager decision: 'approve' or 'reject'."
    )
    reason: str | None = Field(
        default=None, description="Optional note explaining the decision."
    )
    reviewer_id: str | None = Field(
        default=None, description="Optional identifier of the approving manager."
    )


class ExpenseDecision(BaseModel):
    """Final recorded outcome for an expense claim."""

    expense_id: str = Field(description="Identifier of the expense claim.")
    amount: float | None = Field(
        default=None, description="Expense amount when parseable."
    )
    currency: str = Field(default="USD", description="Currency code.")
    status: Literal["approved", "rejected", "invalid"] = Field(
        description="Final decision status."
    )
    reason: str = Field(description="Human-readable explanation for the outcome.")
    reviewed_by: str = Field(
        description="Who made the decision (system, validation, or reviewer ID)."
    )
    review_summary: str | None = Field(
        default=None, description="Optional LLM summary for manager-reviewed claims."
    )

    @field_validator("expense_id", "reason", "reviewed_by")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty")
        return stripped
