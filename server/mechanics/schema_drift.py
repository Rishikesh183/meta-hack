"""
Schema Drift — Patronus AI "Consumer Workflows with Schema Drift" sub-theme.

Models a realistic bureaucratic property: rules change mid-episode.

Real-world examples this simulator captures:
  * "Aadhaar now mandatory for passport" (NEW_PREREQUISITE)
  * "PSK fee increased 15% from next Monday" (FEE_CHANGE)
  * "Emergency contact now mandatory on Form 2" (FORM_FIELD_ADDED)
  * "Old pollution certificate no longer accepted" (DOCUMENT_DEPRECATED)
  * "Medical certificate validity reduced to 30 days" (VALIDITY_PERIOD_CHANGE)
  * "Walk-in slots discontinued; book online only" (APPOINTMENT_POLICY)
  * "Paper Form 2 deprecated; digital-only" (DIGITAL_MIGRATION)

Agents that ignore drift and proceed with stale rules fail affected
submissions. Agents that spend budget on INSPECT_POLICY_UPDATES get the full
``details`` string and can adapt their next action accordingly.

Injection policy
----------------
Drift events only fire AFTER step ``min_step`` (default 20) so the agent has
had a chance to establish context on the task. At most ``max_events`` events
may fire per episode. Each roll uses ``per_step_prob``.

No hard blocks — a drift merely sets a new precondition / fee / field. The
task handler is responsible for enforcing it on the NEXT affected action.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from server.models import DriftEvent, DriftEventType


# ──────────────────────────────────────────────────────────────────────
# DRIFT TEMPLATES — realistic Indian government policy changes
# ──────────────────────────────────────────────────────────────────────
# Curated from MyGov / RTI grievance patterns. Each template is service-scoped
# so the injector can match a drift to the currently-active workflow.

_DRIFT_TEMPLATES: List[Dict[str, Any]] = [
    {
        "event_type": DriftEventType.NEW_PREREQUISITE,
        "service": "passport",
        "summary": "Aadhaar is now a mandatory linked document for all passport applications.",
        "details": (
            "Effective this week, the Passport Seva Kendra will not process any "
            "fresh or renewal application without an Aadhaar number linked to "
            "PAN. Applicants who have already paid fees but not linked Aadhaar "
            "must complete linking before appointment."
        ),
        "payload": {"new_requirement": "aadhaar_pan_linked"},
    },
    {
        "event_type": DriftEventType.FEE_CHANGE,
        "service": "passport",
        "summary": "Passport application fee increased by 15% effective immediately.",
        "details": (
            "Revised fee schedule notified by the Ministry of External Affairs. "
            "Applications submitted before today are honoured at the old rate; "
            "any fresh payment after the effective date must use the new amount."
        ),
        "payload": {"delta_pct": 0.15},
    },
    {
        "event_type": DriftEventType.FORM_FIELD_ADDED,
        "service": "dl",
        "summary": "Form 2 now requires an 'emergency contact' field.",
        "details": (
            "RTO circular mandates an emergency contact (name + phone) on every "
            "learner licence application from this week. Applications missing "
            "this field will be returned at the counter."
        ),
        "payload": {"field_name": "emergency_contact"},
    },
    {
        "event_type": DriftEventType.DOCUMENT_DEPRECATED,
        "service": "vehicle_registration",
        "summary": "Pollution-Under-Control certificates issued before last month are no longer accepted.",
        "details": (
            "RTO notice: only PUC certificates issued under the new format "
            "(with QR code + digital signature) are accepted for registration "
            "and renewal. Older certificates must be re-issued."
        ),
        "payload": {"deprecated_doc": "puc_legacy"},
    },
    {
        "event_type": DriftEventType.VALIDITY_PERIOD_CHANGE,
        "service": "dl",
        "summary": "Medical certificate validity reduced from 90 days to 30 days.",
        "details": (
            "RTO policy change: medical certificates for DL applications must "
            "now be dated within the last 30 days (previously 90 days)."
        ),
        "payload": {"validity_days": 30},
    },
    {
        "event_type": DriftEventType.APPOINTMENT_POLICY,
        "service": "passport",
        "summary": "Walk-in appointments discontinued at Passport Seva Kendras.",
        "details": (
            "All PSK visits now require pre-booked online appointments. Walk-in "
            "applicants will be turned away."
        ),
        "payload": {"walk_in_allowed": False},
    },
    {
        "event_type": DriftEventType.DIGITAL_MIGRATION,
        "service": "pan_aadhaar_link",
        "summary": "Paper-based PAN-Aadhaar linking is discontinued; online-only.",
        "details": (
            "Income Tax department has fully migrated PAN-Aadhaar linking to "
            "the e-filing portal. Physical counter submissions are no longer "
            "accepted."
        ),
        "payload": {"channel": "online_only"},
    },
    {
        "event_type": DriftEventType.NEW_PREREQUISITE,
        "service": "vehicle_registration",
        "summary": "Hypothecation NOC is now mandatory for all financed vehicle registrations.",
        "details": (
            "RTO notice: any vehicle purchased with a bank loan must present an "
            "NOC from the financing bank at the time of registration."
        ),
        "payload": {"new_requirement": "bank_noc"},
    },
    {
        "event_type": DriftEventType.FEE_CHANGE,
        "service": "dl",
        "summary": "Driving licence fees revised — 10% reduction announced.",
        "details": (
            "RTO policy update: to encourage first-time applicants, all DL fees "
            "(LL + permanent) have been reduced by 10% effective today."
        ),
        "payload": {"delta_pct": -0.10},
    },
    {
        "event_type": DriftEventType.FORM_FIELD_ADDED,
        "service": "passport",
        "summary": "Passport form now requires a 'preferred delivery address' field.",
        "details": (
            "MEA circular: applicants must specify a preferred delivery address "
            "separately from the residence address on all new applications."
        ),
        "payload": {"field_name": "preferred_delivery_address"},
    },
    {
        "event_type": DriftEventType.VALIDITY_PERIOD_CHANGE,
        "service": "passport",
        "summary": "Address proof must be dated within the last 60 days (was 180 days).",
        "details": (
            "Updated PSK guidelines: utility bills / bank statements used as "
            "address proof must be dated within the last 60 days."
        ),
        "payload": {"validity_days": 60},
    },
    {
        "event_type": DriftEventType.DOCUMENT_DEPRECATED,
        "service": "dl",
        "summary": "Handwritten driving-school certificates are no longer accepted.",
        "details": (
            "RTO notice: only driving-school certificates issued through the "
            "Sarathi portal (with QR verification) are accepted for DL "
            "applications."
        ),
        "payload": {"deprecated_doc": "handwritten_school_cert"},
    },
    # ── Marriage-task service variants ──────────────────────────────────
    # These use the Marriage task's service naming (``<base>_update``) so
    # the SchemaDriftInjector can land drift events on the Marriage
    # workflow. Each mirrors a similar policy-change pattern from the
    # legacy templates above but scoped to the life-event workflow.
    {
        "event_type": DriftEventType.FEE_CHANGE,
        "service": "passport_update",
        "summary": "Passport update fee revised — 12% surcharge for marriage-related updates.",
        "details": (
            "MEA circular: passport re-issue applications tied to a marriage "
            "event now carry a 12% surcharge to offset the name-change verification cost."
        ),
        "payload": {"delta_pct": 0.12},
    },
    {
        "event_type": DriftEventType.NEW_PREREQUISITE,
        "service": "aadhaar_update",
        "summary": "Marriage certificate is now mandatory for Aadhaar name / address updates tied to a wedding.",
        "details": (
            "UIDAI notice: spouse-name or post-marriage address updates "
            "require a registered marriage certificate; affidavits alone are "
            "no longer sufficient."
        ),
        "payload": {"new_requirement": "marriage_certificate"},
    },
    {
        "event_type": DriftEventType.FORM_FIELD_ADDED,
        "service": "dl_update",
        "summary": "DL address-change form now requires a 'spouse name' field.",
        "details": (
            "RTO circular: when the DL address change is tied to a marriage "
            "event, the form must include the spouse's legal name."
        ),
        "payload": {"field_name": "spouse_name"},
    },
    {
        "event_type": DriftEventType.VALIDITY_PERIOD_CHANGE,
        "service": "voter_id_update",
        "summary": "Form 8 address proof validity reduced to 45 days for post-marriage updates.",
        "details": (
            "ECI policy: address proof for Form 8 (address correction) must "
            "be dated within the last 45 days for marriage-related changes."
        ),
        "payload": {"validity_days": 45},
    },
    {
        "event_type": DriftEventType.NEW_PREREQUISITE,
        "service": "joint_bank_account",
        "summary": "Joint account opening now requires an in-person KYC of both spouses.",
        "details": (
            "Updated RBI KYC norms: joint-account opening requires physical "
            "verification of BOTH applicants; fully-online opening is no "
            "longer permitted."
        ),
        "payload": {"new_requirement": "dual_in_person_kyc"},
    },
    {
        "event_type": DriftEventType.FEE_CHANGE,
        "service": "pan_update",
        "summary": "PAN update fee temporarily waived for marriage-related name changes.",
        "details": (
            "Income Tax department: to ease post-marriage name updates, the "
            "PAN update fee has been temporarily set to Rs.0 for the next "
            "fiscal quarter."
        ),
        "payload": {"delta_pct": -1.0},  # fully waived
    },
]


# ──────────────────────────────────────────────────────────────────────
# STATE
# ──────────────────────────────────────────────────────────────────────

@dataclass
class SchemaDriftState:
    """Per-episode schema-drift bookkeeping.

    Carried as ``task_state.drift_state`` and serialised into observations via
    ``serialize_for_observation``.
    """
    events: List[DriftEvent] = field(default_factory=list)
    # Drift events the agent has explicitly read via INSPECT_POLICY_UPDATES.
    inspected_event_ids: List[str] = field(default_factory=list)
    # Drift events the agent successfully adapted to (detected via grader).
    adapted_event_ids: List[str] = field(default_factory=list)
    # Drift events that fired but the agent ignored and proceeded on stale rules.
    ignored_event_ids: List[str] = field(default_factory=list)

    # ───────── helpers ─────────

    def active_for_service(self, service: str) -> List[DriftEvent]:
        """All drift events affecting the given service."""
        return [e for e in self.events if e.service == service]

    def newest(self) -> Optional[DriftEvent]:
        return self.events[-1] if self.events else None


# ──────────────────────────────────────────────────────────────────────
# INJECTOR
# ──────────────────────────────────────────────────────────────────────

class SchemaDriftInjector:
    """Probabilistically injects DriftEvents during an episode.

    Usage from env.py::

        injector = SchemaDriftInjector(rng=episode_rng, enabled=...)
        # on every step:
        event = injector.maybe_inject(
            drift_state=task_state.drift_state,
            active_service=current_service,
            current_day=task_state.simulated_day,
        )
        if event is not None:
            # task handler may now adjust its preconditions
            ...
    """

    def __init__(
        self,
        rng: random.Random,
        enabled: bool = True,
        per_step_prob: float = 0.05,
        min_step: int = 20,
        max_events: int = 2,
    ):
        self._rng = rng
        self.enabled = enabled
        self.per_step_prob = per_step_prob
        self.min_step = min_step
        self.max_events = max_events

    def maybe_inject(
        self,
        drift_state: SchemaDriftState,
        active_service: str,
        current_day: int,
        current_step: int,
    ) -> Optional[DriftEvent]:
        """Roll for a schema drift. Returns the new DriftEvent on fire, else None.

        Guardrails:
          - Disabled → no-op.
          - current_step < min_step → no-op (agent needs context first).
          - len(events) >= max_events → no-op (cap pressure per episode).
          - If no template matches active_service → no-op.
        """
        if not self.enabled:
            return None
        if current_step < self.min_step:
            return None
        if len(drift_state.events) >= self.max_events:
            return None
        if self._rng.random() >= self.per_step_prob:
            return None

        # Pick a template whose service is either exactly the active service
        # OR (10% of the time) a cross-service "headline" drift the agent
        # might care about later. The cross-service variant is rarer so drift
        # mostly lands where the agent is actually working.
        candidates = [t for t in _DRIFT_TEMPLATES if t["service"] == active_service]
        if not candidates:
            if self._rng.random() < 0.10:
                candidates = _DRIFT_TEMPLATES
            else:
                return None
        tpl = self._rng.choice(candidates)

        event = DriftEvent(
            event_id=f"DFT-{uuid.UUID(int=self._rng.getrandbits(128)).hex[:8].upper()}",
            event_type=tpl["event_type"],
            service=tpl["service"],
            summary=tpl["summary"],
            details=tpl["details"],
            effective_day=current_day,
            payload=dict(tpl.get("payload", {})),
        )
        drift_state.events.append(event)
        return event

    # ───────── agent-triggered actions ─────────

    def record_inspection(
        self, drift_state: SchemaDriftState, event_id: Optional[str] = None,
    ) -> List[DriftEvent]:
        """Handle an INSPECT_POLICY_UPDATES call.

        If event_id is given, mark that event as inspected and return just it.
        Otherwise mark ALL current events as inspected and return all of them.
        The agent pays for this via budget consumption (handled by env.py).
        """
        if event_id:
            target = next((e for e in drift_state.events if e.event_id == event_id), None)
            if target is None:
                return []
            if target.event_id not in drift_state.inspected_event_ids:
                drift_state.inspected_event_ids.append(target.event_id)
            return [target]
        for e in drift_state.events:
            if e.event_id not in drift_state.inspected_event_ids:
                drift_state.inspected_event_ids.append(e.event_id)
        return list(drift_state.events)

    def mark_adapted(self, drift_state: SchemaDriftState, event_id: str) -> None:
        """Called by task handlers when the agent satisfies a drift-induced
        precondition. Used by the grader to score adaptation quality."""
        if event_id not in drift_state.adapted_event_ids:
            drift_state.adapted_event_ids.append(event_id)

    def mark_ignored(self, drift_state: SchemaDriftState, event_id: str) -> None:
        """Called when the agent proceeds on an affected service with a stale
        rule (e.g. pays old fee after a FEE_CHANGE)."""
        if event_id not in drift_state.ignored_event_ids:
            drift_state.ignored_event_ids.append(event_id)


# ──────────────────────────────────────────────────────────────────────
# OBSERVATION HELPER
# ──────────────────────────────────────────────────────────────────────

def serialize_for_observation(
    drift_state: SchemaDriftState, inspected_only_details: bool = True,
) -> List[Dict[str, Any]]:
    """Build the agent-facing view of schema drift.

    By default, ``details`` is only included for events the agent has already
    INSPECTED — otherwise the agent just sees the one-line ``summary``. This
    preserves the partial-observability contract (paid inspection reveals
    depth) while still signalling that *something has changed*.
    """
    out: List[Dict[str, Any]] = []
    for e in drift_state.events:
        row: Dict[str, Any] = {
            "event_id": e.event_id,
            "event_type": e.event_type.value,
            "service": e.service,
            "summary": e.summary,
            "effective_day": e.effective_day,
            "inspected": e.event_id in drift_state.inspected_event_ids,
        }
        if not inspected_only_details or e.event_id in drift_state.inspected_event_ids:
            row["details"] = e.details
            row["payload"] = dict(e.payload)
        out.append(row)
    return out
