"""
Fault-injection layer — centralizes the three classes of realistic
infrastructure failures the agent must learn to recover from:

  * PAYMENT_FAILURE   — gateway hangs, tx stays PENDING, fee_paid is reverted.
                        Agent must call check_payment_status(ref=...) before
                        retrying pay_fee. Prevents double-charging.
  * CLERK_REJECTION   — clerk at the counter rejects a submission with a
                        structured reason. Agent must fix_document(target=
                        suggested_fix_target) then resubmit.
  * SERVER_DOWNTIME   — transient "server busy, try again" error on any
                        execution/diagnostic action that touches the backend.
                        Agent must wait(hours=1) then retry.

Faults are probabilistic but seeded from a shared RNG so each episode is
reproducible.  Each service can only fail once per episode (to avoid infinite
loops while still forcing the recovery path to be exercised).

The injector is deliberately task-agnostic — it operates on ``FaultState``
and ``last_payment_service`` / ``last_submission_service`` markers that every
task handler sets after a successful pay_fee / submit_application call.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from server.models import (
    ActionType,
    FaultEvent,
    PaymentStatus,
    PaymentTransaction,
    RejectionReason,
)


# ──────────────────────────────────────────────────────────────────────
# FAULT PROBABILITIES — tuned against real-world failure data
# ──────────────────────────────────────────────────────────────────────

PAYMENT_FAILURE_RATE = 0.05   # 5% of pay_fee calls
CLERK_REJECTION_RATE = 0.10   # 10% of submit_application calls
SERVER_DOWNTIME_RATE = 0.03   # 3% of backend-bound actions

# When a clerk rejection fires, this fraction of rejections are AMBIGUOUS —
# the clerk gives no suggested_fix_target and the agent must investigate.
# The remainder are clear structured rejections. Tuning this rate affects
# how often the agent's diagnosis skill is stressed post-failure.
AMBIGUOUS_REJECTION_SPLIT = 0.5

# Downtime can strike any action that hits the backend (state-changing or
# status-polling).  Pure reasoning actions (CHECK_PREREQUISITES,
# COMPARE_DOCUMENTS, EVALUATE_OPTIONS, CHECK_ELIGIBILITY, WAIT) are local
# reasoning / time-advance so they are not affected.
DOWNTIMEABLE_ACTIONS = {
    ActionType.GATHER_DOCUMENT,
    ActionType.FILL_FORM,
    ActionType.PAY_FEE,
    ActionType.BOOK_APPOINTMENT,
    ActionType.SUBMIT_APPLICATION,
    ActionType.FIX_DOCUMENT,
    ActionType.TAKE_TEST,
    ActionType.APPEAL_REJECTION,
    ActionType.CHECK_STATUS,
    ActionType.CHECK_PAYMENT_STATUS,
}


# Canonical clerk-rejection templates — one is chosen at random on each
# rejection event.  ``suggested_fix_target`` is the string the agent must
# pass to fix_document(target=...) to clear the rejection.
_REJECTION_TEMPLATES: List[Dict[str, str]] = [
    {
        "code": "photo_unclear",
        "description": "Photograph does not meet specification (blurry / wrong size / shadow on face).",
        "suggested_fix_target": "photo",
    },
    {
        "code": "signature_mismatch",
        "description": "Signature on the form does not match the signature on the ID documents.",
        "suggested_fix_target": "signature",
    },
    {
        "code": "supporting_doc_stale",
        "description": "A supporting document is older than the accepted validity window; provide a recent copy.",
        "suggested_fix_target": "supporting_document",
    },
    {
        "code": "address_proof_insufficient",
        "description": "Address proof is not on the clerk's accepted list or is in another family member's name.",
        "suggested_fix_target": "address_proof",
    },
    {
        "code": "form_data_mismatch",
        "description": "A detail on the form does not match the underlying document (casing / spelling / date).",
        "suggested_fix_target": "form_data",
    },
]


# AMBIGUOUS rejection templates — the clerk says "something is wrong" but
# refuses to point at a specific field. The ``suggested_fix_target`` is the
# HIDDEN ground truth (internal use only — NEVER serialized to the agent).
# The agent must use existing diagnostic actions (compare_documents,
# check_prerequisites, check_eligibility) to figure out the right fix target.
_AMBIGUOUS_TEMPLATES: List[Dict[str, str]] = [
    {
        "code": "application_non_compliant",
        "description": "Application does not meet requirements. Submit again after correction.",
        "suggested_fix_target": "photo",
    },
    {
        "code": "documentation_insufficient",
        "description": "Documentation is insufficient. Please review and resubmit.",
        "suggested_fix_target": "supporting_document",
    },
    {
        "code": "form_verification_failed",
        "description": "Verification of the submitted form has failed. Further review required.",
        "suggested_fix_target": "form_data",
    },
    {
        "code": "standards_not_met",
        "description": "Submission does not satisfy departmental standards. Resubmit once corrected.",
        "suggested_fix_target": "signature",
    },
    {
        "code": "eligibility_concerns",
        "description": "Concerns raised regarding eligibility. Address and resubmit.",
        "suggested_fix_target": "address_proof",
    },
]


def _new_ref(rng: random.Random) -> str:
    """Generate an opaque 10-char transaction reference (like real gateway refs)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/I/1 to avoid confusion
    return "TXN-" + "".join(rng.choices(alphabet, k=10))


# ──────────────────────────────────────────────────────────────────────
# FAULT STATE — attached to every task state instance
# ──────────────────────────────────────────────────────────────────────

@dataclass
class FaultState:
    """Per-episode fault bookkeeping owned by each task_state."""

    # Payment ledger — every pay_fee attempt appends one entry
    payments: List[PaymentTransaction] = field(default_factory=list)

    # Clerk-rejection ledger
    pending_rejection: Optional[RejectionReason] = None
    rejection_history: List[RejectionReason] = field(default_factory=list)
    rejected_services: Set[str] = field(default_factory=set)

    # Services for which the agent has already eaten one payment failure.
    # Used to guarantee liveness: no service fails twice.
    failed_payment_services: Set[str] = field(default_factory=set)

    # Server-downtime events (one per transient failure).
    busy_event_count: int = 0
    downtime_retry_count: int = 0

    # Ambiguous-rejection investigation tracking.
    # Each time the agent submits fix_document(target=X) while an ambiguous
    # rejection is pending AND X != the hidden ground-truth target, this
    # counter increments. Used by the grader to reward efficient deduction.
    ambiguous_wrong_guesses: int = 0
    ambiguous_rejections_resolved: int = 0

    # Timeline of ALL fault events for grader/trajectory introspection.
    fault_events: List[Dict[str, Any]] = field(default_factory=list)

    # One-shot markers set by task handlers on success of pay_fee /
    # submit_application. Consumed (and cleared) by FaultInjector.
    last_payment_service: Optional[str] = None
    last_payment_amount: Optional[float] = None
    last_submission_service: Optional[str] = None

    # ───────── helpers ─────────

    def pending_tx(self) -> Optional[PaymentTransaction]:
        for tx in self.payments:
            if tx.status == PaymentStatus.PENDING:
                return tx
        return None

    def has_active_rejection(self) -> bool:
        return self.pending_rejection is not None

    def total_fault_count(self) -> int:
        """How many faults this episode produced (for grader resilience dim)."""
        return len(self.fault_events)

    def recoveries(self) -> int:
        """How many faults have been cleanly recovered from."""
        recovered = 0
        for tx in self.payments:
            if tx.status == PaymentStatus.FAILED:
                # A failed tx is "recovered" once a later tx of same service succeeds
                if any(t.service == tx.service and t.status == PaymentStatus.SUCCESS
                       and self.payments.index(t) > self.payments.index(tx)
                       for t in self.payments):
                    recovered += 1
        # All clerk rejections that are no longer pending were handled
        recovered += sum(1 for r in self.rejection_history
                         if self.pending_rejection is None or r.code != self.pending_rejection.code)
        # Server-busy retries that produced eventual success counted in downtime_retry_count
        recovered += self.downtime_retry_count
        return recovered


# ──────────────────────────────────────────────────────────────────────
# FAULT INJECTOR
# ──────────────────────────────────────────────────────────────────────

class FaultInjector:
    """Owns the RNG and the probability tables for fault injection.

    All task-agnostic logic lives here. Tasks set markers; this class reads
    them, decides whether to flip the outcome, and mutates ``FaultState``.
    """

    def __init__(
        self,
        rng: random.Random,
        enabled: bool = True,
        payment_rate: float = PAYMENT_FAILURE_RATE,
        rejection_rate: float = CLERK_REJECTION_RATE,
        downtime_rate: float = SERVER_DOWNTIME_RATE,
        ambiguous_split: float = AMBIGUOUS_REJECTION_SPLIT,
    ):
        self._rng = rng
        self.enabled = enabled
        self.payment_rate = payment_rate
        self.rejection_rate = rejection_rate
        self.downtime_rate = downtime_rate
        self.ambiguous_split = ambiguous_split

    # ───────── server downtime ─────────

    def should_inject_downtime(self, action_type: ActionType) -> bool:
        """Roll for a transient 'server busy' outcome. Called BEFORE the task
        handler runs; if True, the action is short-circuited with an error and
        no state change."""
        if not self.enabled:
            return False
        if action_type not in DOWNTIMEABLE_ACTIONS:
            return False
        return self._rng.random() < self.downtime_rate

    def record_busy(self, fault_state: FaultState, action_type: ActionType, day: int) -> None:
        fault_state.busy_event_count += 1
        fault_state.fault_events.append({
            "type": FaultEvent.SERVER_DOWNTIME.value,
            "action": action_type.value,
            "day": day,
        })

    def record_downtime_retry_success(self, fault_state: FaultState) -> None:
        """Call when an action that previously hit downtime eventually succeeds.
        Used for the fault-resilience grader dimension."""
        fault_state.downtime_retry_count += 1

    # ───────── payment gateway ─────────

    def roll_payment(
        self, fault_state: FaultState, service: str, amount: float, day: int
    ) -> PaymentTransaction:
        """Create a PaymentTransaction and probabilistically mark it PENDING
        (gateway timeout — fee not actually recorded) or SUCCESS. Each service
        can only fail once per episode."""
        ref = _new_ref(self._rng)
        tx = PaymentTransaction(
            ref=ref, amount=amount, service=service, created_day=day,
        )
        already_failed_once = service in fault_state.failed_payment_services
        if (self.enabled
                and not already_failed_once
                and self._rng.random() < self.payment_rate):
            tx.status = PaymentStatus.PENDING
            tx.failure_reason = "gateway_timeout"
            fault_state.failed_payment_services.add(service)
            fault_state.fault_events.append({
                "type": FaultEvent.PAYMENT_FAILURE.value,
                "ref": ref,
                "service": service,
                "day": day,
            })
        else:
            tx.status = PaymentStatus.SUCCESS
        fault_state.payments.append(tx)
        return tx

    def resolve_payment_status(
        self, fault_state: FaultState, ref: Optional[str] = None
    ) -> Optional[PaymentTransaction]:
        """Finalize a PENDING tx (identified by ref or the first pending tx
        otherwise).  PENDING → FAILED once the gateway is queried. Funds (if
        debited) are returned to the agent per real-world behaviour."""
        target: Optional[PaymentTransaction] = None
        for tx in fault_state.payments:
            if ref is None:
                if tx.status == PaymentStatus.PENDING:
                    target = tx
                    break
            elif tx.ref == ref:
                target = tx
                break
        if target is not None and target.status == PaymentStatus.PENDING:
            target.status = PaymentStatus.FAILED
        return target

    # ───────── clerk rejection ─────────

    def roll_clerk_rejection(
        self, fault_state: FaultState, service: str, day: int
    ) -> Optional[RejectionReason]:
        """Probabilistically return a RejectionReason to attach to a
        just-succeeded SUBMIT_APPLICATION. Each service can only be rejected
        once per episode.

        With probability ``AMBIGUOUS_REJECTION_SPLIT`` the rejection is
        AMBIGUOUS — a cryptic code + description are shown but the actual
        fix_target is hidden from the agent. The agent must reason about
        which document needs fixing on its own."""
        if not self.enabled:
            return None
        if service in fault_state.rejected_services:
            return None
        if self._rng.random() >= self.rejection_rate:
            return None

        # Decide clear-vs-ambiguous, then pick a template from the chosen pool.
        is_ambiguous = self._rng.random() < self.ambiguous_split
        pool = _AMBIGUOUS_TEMPLATES if is_ambiguous else _REJECTION_TEMPLATES
        tpl = self._rng.choice(pool)

        reason = RejectionReason(
            code=tpl["code"],
            description=tpl["description"],
            suggested_fix_target=tpl["suggested_fix_target"],
            is_ambiguous=is_ambiguous,
            rejected_on_day=day,
        )
        fault_state.pending_rejection = reason
        fault_state.rejection_history.append(reason)
        fault_state.rejected_services.add(service)
        fault_state.fault_events.append({
            "type": (FaultEvent.AMBIGUOUS_REJECTION.value
                     if is_ambiguous else FaultEvent.CLERK_REJECTION.value),
            "code": reason.code,
            "service": service,
            "day": day,
        })
        return reason

    def clear_rejection(self, fault_state: FaultState) -> Optional[RejectionReason]:
        """Called by the env when the agent supplies the correct
        fix_document target.  Returns the cleared rejection (or None)."""
        reason = fault_state.pending_rejection
        fault_state.pending_rejection = None
        if reason is not None and reason.is_ambiguous:
            fault_state.ambiguous_rejections_resolved += 1
        return reason

    def record_ambiguous_wrong_guess(self, fault_state: FaultState) -> None:
        """Called when the agent submits fix_document(target=X) while an
        ambiguous rejection is pending and X != the hidden ground-truth.
        Increments the wrong-guess counter used by the grader."""
        fault_state.ambiguous_wrong_guesses += 1


# ──────────────────────────────────────────────────────────────────────
# OBSERVATION HELPERS
# ──────────────────────────────────────────────────────────────────────

def serialize_fault_state(fault_state: FaultState) -> Dict[str, Any]:
    """Build the public view of fault state that goes into Observation.

    CRITICAL: when ``pending_rejection.is_ambiguous`` is True, the
    ``suggested_fix_target`` field is intentionally set to None in the
    serialized view — the agent MUST NOT see the ground-truth fix target.
    This enforces the 'investigate on your own' contract of ambiguous
    rejections. The internal RejectionReason object still carries the real
    target so the env can validate correct fix_document calls.
    """
    pending = fault_state.pending_rejection
    return {
        "payment_transactions": [
            {
                "ref": tx.ref,
                "amount": tx.amount,
                "service": tx.service,
                "status": tx.status.value,
                "created_day": tx.created_day,
                "failure_reason": tx.failure_reason,
            }
            for tx in fault_state.payments
        ],
        "pending_rejection": (
            {
                "code": pending.code,
                "description": pending.description,
                # Hidden when ambiguous — forces investigation
                "suggested_fix_target": (
                    None if pending.is_ambiguous else pending.suggested_fix_target
                ),
                "is_ambiguous": pending.is_ambiguous,
                "rejected_on_day": pending.rejected_on_day,
            }
            if pending
            else None
        ),
        "server_busy_events": fault_state.busy_event_count,
        "fault_events_total": len(fault_state.fault_events),
        "ambiguous_wrong_guesses": fault_state.ambiguous_wrong_guesses,
    }
