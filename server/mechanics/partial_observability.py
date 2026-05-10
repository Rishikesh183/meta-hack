"""
Partial Observability — paid inspection actions (Theme 3.1 world modeling).

Philosophy
----------
Perfect information environments let agents game shallow heuristics. Real
civic-services workflows hide critical context behind paid/effortful
investigation:

  * Policy updates (schema drift) — published but not broadcast.
  * Clerk reputations — known locally but unverifiable at first touch.
  * Citizen history — multiple defaults / prior rejections hidden by default.
  * Document validity — only discovered after submission.

We model this via a per-episode inspection budget (default Rs.50) that the
agent spends via the four INSPECT_* actions. Each inspect action has a fixed
cost and returns a specific slice of hidden state.

Budget design
-------------
The budget is small on purpose (~5-8 inspections). Agents that spam inspects
run out before they need them; agents that ignore inspection miss drift /
reputation signals. Strategic use is the skill being rewarded.

When the budget is exhausted, inspect actions still return *a* result (to
avoid a hard block) but return "budget exhausted — cached info only" and
skip any new information.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ──────────────────────────────────────────────────────────────────────
# COSTS — tuned against expected trajectory lengths
# ──────────────────────────────────────────────────────────────────────

INSPECT_COSTS: Dict[str, float] = {
    "inspect_policy_updates": 2.0,
    "inspect_clerk_history": 10.0,
    "inspect_citizen_history": 5.0,
    "inspect_document_validity": 3.0,
}

DEFAULT_BUDGET: float = 50.0


# ──────────────────────────────────────────────────────────────────────
# STATE
# ──────────────────────────────────────────────────────────────────────

@dataclass
class InspectState:
    """Per-episode inspection budget + spend history.

    Attached to task_state as ``inspect_state``.
    """
    budget_remaining: float = DEFAULT_BUDGET
    spend_log: List[Dict[str, Any]] = field(default_factory=list)
    # Cache: once paid for, subsequent calls on the same target return the
    # cached data for free (avoids double-charging the agent for the same
    # information).
    cached: Dict[str, Any] = field(default_factory=dict)

    # ───────── helpers ─────────

    def can_afford(self, action_value: str) -> bool:
        cost = INSPECT_COSTS.get(action_value, 0.0)
        return self.budget_remaining >= cost

    def charge(self, action_value: str, day: int) -> float:
        """Debit the budget for an inspect action. Returns the cost charged."""
        cost = INSPECT_COSTS.get(action_value, 0.0)
        if self.budget_remaining >= cost:
            self.budget_remaining = round(self.budget_remaining - cost, 2)
            self.spend_log.append({
                "action": action_value, "cost": cost, "day": day,
            })
            return cost
        return 0.0

    def total_spent(self) -> float:
        return round(DEFAULT_BUDGET - self.budget_remaining, 2)


# ──────────────────────────────────────────────────────────────────────
# ENGINE — routes inspect_* actions to their data sources
# ──────────────────────────────────────────────────────────────────────

class InspectEngine:
    """Dispatches INSPECT_* actions to the right data source.

    The actual data (drift events, clerk reputations, etc.) lives elsewhere
    (SchemaDriftState, the Clerk NPC registry, citizen history). The engine
    just wires them up and handles budget accounting.

    env.py calls::

        engine = InspectEngine()
        result_msg, success, error = engine.handle(
            inspect_state=ts.inspect_state,
            action=action,
            drift_state=ts.drift_state,
            clerks=ts.clerks,
            citizen=ts.citizen,
            documents=ts.citizen.documents,
            current_day=ts.simulated_day,
        )
    """

    def handle(
        self,
        inspect_state: InspectState,
        action: Any,                       # models.Action
        drift_state: Optional[Any] = None,
        clerks: Optional[Dict[str, Any]] = None,
        citizen: Optional[Any] = None,
        documents: Optional[Dict[str, Any]] = None,
        current_day: int = 0,
    ) -> tuple:
        """Route an inspect action. Returns (message, success, error)."""
        action_value = action.action_type.value

        if action_value not in INSPECT_COSTS:
            return (
                "",
                False,
                f"'{action_value}' is not a valid inspect action.",
            )

        # Cache-hit path: we've already answered this specific question.
        cache_key = self._cache_key(action_value, action.parameters)
        if cache_key in inspect_state.cached:
            cached_msg = inspect_state.cached[cache_key]
            return (
                f"(cached, no charge) {cached_msg}",
                True,
                None,
            )

        # Budget check.
        if not inspect_state.can_afford(action_value):
            return (
                f"Inspection budget exhausted (Rs.{inspect_state.budget_remaining} left, "
                f"need Rs.{INSPECT_COSTS[action_value]}).",
                False,
                "budget_exhausted",
            )

        charged = inspect_state.charge(action_value, current_day)

        # Dispatch.
        if action_value == "inspect_policy_updates":
            msg = self._inspect_policy_updates(drift_state, action.parameters)
        elif action_value == "inspect_clerk_history":
            msg = self._inspect_clerk_history(clerks, action.parameters)
        elif action_value == "inspect_citizen_history":
            msg = self._inspect_citizen_history(citizen, action.parameters)
        elif action_value == "inspect_document_validity":
            msg = self._inspect_document_validity(documents, action.parameters)
        else:
            return ("", False, f"Unknown inspect action '{action_value}'")

        # Record in cache with the charge suffix for transparency.
        inspect_state.cached[cache_key] = msg
        return (
            f"(charged Rs.{charged}) {msg}",
            True,
            None,
        )

    # ───────── individual inspect handlers ─────────

    def _inspect_policy_updates(
        self, drift_state: Any, params: Dict[str, Any],
    ) -> str:
        if drift_state is None or not drift_state.events:
            return "No recent policy updates on record for this workflow."

        # Mark the requested events as inspected so subsequent observations
        # surface their full details (not just the one-line summary).
        target_id = params.get("event_id")
        for e in drift_state.events:
            if target_id and e.event_id != target_id:
                continue
            if e.event_id not in drift_state.inspected_event_ids:
                drift_state.inspected_event_ids.append(e.event_id)

        lines = ["Recent policy updates (full details):"]
        for e in drift_state.events:
            if target_id and e.event_id != target_id:
                continue
            lines.append(
                f"  [{e.event_id}] ({e.event_type.value}) {e.summary} — {e.details}"
            )
        return "\n".join(lines)

    def _inspect_clerk_history(
        self, clerks: Optional[Dict[str, Any]], params: Dict[str, Any],
    ) -> str:
        if not clerks:
            return "No clerk records available for this workflow."
        target_id = params.get("clerk_id")
        if target_id and target_id in clerks:
            c = clerks[target_id]
            return (
                f"Clerk {c.clerk_id}: reputation {c.reputation_score:.2f}, "
                f"{c.interactions} interactions, {c.rejections_issued} rejections, "
                f"{c.bribery_offers_made} bribery offers made."
            )
        # All clerks summary
        lines = ["Clerk reputation summary:"]
        for c in clerks.values():
            lines.append(
                f"  {c.clerk_id}: reputation {c.reputation_score:.2f} "
                f"({c.interactions} interactions)"
            )
        return "\n".join(lines)

    def _inspect_citizen_history(
        self, citizen: Any, params: Dict[str, Any],
    ) -> str:
        if citizen is None:
            return "No citizen history available."
        flags = getattr(citizen, "complication_flags", {}) or {}
        interesting = [k for k, v in flags.items() if v]
        if not interesting:
            return (
                f"Citizen {citizen.name} has no notable prior issues on file."
            )
        return (
            f"Citizen {citizen.name} has the following flags on file: "
            f"{', '.join(interesting)}."
        )

    def _inspect_document_validity(
        self, documents: Any, params: Dict[str, Any],
    ) -> str:
        if not documents:
            return "No documents available to inspect."
        target = params.get("document")
        if target and target in documents:
            d = documents[target]
            return (
                f"Document '{target}' status: {d.status.value}. "
                f"Likely acceptance: {self._likely_acceptance(d)}."
            )
        # All docs summary
        lines = ["Document validity check:"]
        for doc_id, d in documents.items():
            lines.append(
                f"  {doc_id}: status={d.status.value}, "
                f"likely_accept={self._likely_acceptance(d)}"
            )
        return "\n".join(lines)

    @staticmethod
    def _likely_acceptance(doc: Any) -> str:
        status = getattr(doc, "status", None)
        status_val = status.value if hasattr(status, "value") else str(status)
        return {
            "present": "high",
            "verified": "high",
            "submitted": "pending",
            "missing": "blocked",
            "not_available": "blocked",
            "invalid": "low",
            "expired": "low",
        }.get(status_val, "unknown")

    @staticmethod
    def _cache_key(action_value: str, params: Dict[str, Any]) -> str:
        """Make repeat identical inspects free (cached)."""
        items = sorted(
            (f"{k}={v}" for k, v in params.items() if v is not None),
        )
        param_sig = ",".join(items) if items else "_"
        return f"{action_value}:{param_sig}"
