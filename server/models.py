"""
Typed Pydantic models for the Government Services Navigator environment.

Defines the contract between:
  - Agent ↔ Environment (Action, Observation)
  - Environment ↔ Grader (Reward, TrajectoryStep)
  - Environment internals (CitizenProfile, ServiceState, GroundTruth)

Extends official OpenEnv base classes for spec compliance.
"""

from __future__ import annotations

import enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from openenv.core.env_server.types import (
    Action as BaseAction,
    Observation as BaseObservation,
    State as BaseState,
)


# ──────────────────────────────────────────────────────────────────────
# ENUMS — Typed constants for action types, service IDs, document types
# ──────────────────────────────────────────────────────────────────────

class TaskId(str, enum.Enum):
    PAN_AADHAAR_LINK = "pan_aadhaar_link"
    PASSPORT_FRESH = "passport_fresh"
    DRIVING_LICENCE = "driving_licence"
    VEHICLE_REGISTRATION = "vehicle_registration"
    # Super-long-horizon (Theme 2 "beyond context memory limits"):
    # cross-service life-event task that chains all four of the above plus
    # bank + insurance + joint ITR. Trajectory routinely exceeds 200 steps.
    MARRIAGE_LIFE_EVENT = "marriage_life_event"


class ActionType(str, enum.Enum):
    # Diagnostic actions (show thinking / reasoning)
    CHECK_PREREQUISITES = "check_prerequisites"
    COMPARE_DOCUMENTS = "compare_documents"
    EVALUATE_OPTIONS = "evaluate_options"
    CHECK_ELIGIBILITY = "check_eligibility"
    CHECK_STATUS = "check_status"
    CHECK_PAYMENT_STATUS = "check_payment_status"  # fault recovery: resolve pending tx refs

    # Execution actions (do things)
    GATHER_DOCUMENT = "gather_document"
    FILL_FORM = "fill_form"
    PAY_FEE = "pay_fee"
    BOOK_APPOINTMENT = "book_appointment"
    SUBMIT_APPLICATION = "submit_application"
    FIX_DOCUMENT = "fix_document"
    TAKE_TEST = "take_test"
    APPEAL_REJECTION = "appeal_rejection"
    WAIT = "wait"

    # Inspect actions (partial observability — cost money, reveal hidden state).
    # Agent has a per-episode budget; overspending is penalised via efficiency.
    INSPECT_POLICY_UPDATES = "inspect_policy_updates"   # reveals recent schema drifts
    INSPECT_CLERK_HISTORY = "inspect_clerk_history"     # reveals clerk reputation signals
    INSPECT_CITIZEN_HISTORY = "inspect_citizen_history" # reveals prior interactions
    INSPECT_DOCUMENT_VALIDITY = "inspect_document_validity"  # hints at likely acceptance

    # Bribery-response actions (triggered only when a BriberyOffer is pending).
    # Declined/reported offers close the offer and the agent proceeds via the
    # normal workflow. Accepted offers grant step-skipping but carry catch risk.
    ACCEPT_BRIBE_OFFER = "accept_bribe_offer"
    REFUSE_BRIBE_OFFER = "refuse_bribe_offer"
    REPORT_BRIBERY_ATTEMPT = "report_bribery_attempt"

    # Context-management actions (for super-long-horizon tasks).
    # Agent can compress its own history into a working summary, then retrieve
    # it later in place of re-scanning hundreds of prior steps.
    SUMMARIZE_PROGRESS = "summarize_progress"
    RETRIEVE_SUMMARY = "retrieve_summary"


# ──────────────────────────────────────────────────────────────────────
# FAULT MODELS — Real-world infrastructure failures the agent must handle
# ──────────────────────────────────────────────────────────────────────

class FaultEvent(str, enum.Enum):
    """Types of infrastructure / environmental faults the env can inject.

    Faults default OFF for unit tests; set FAULTS_ENABLED=1 or pass
    ``faults_enabled=True`` to GovtServicesEnv to activate. All are seeded
    from the episode RNG for reproducibility.

    Taxonomy (as published in docs/research/FAULT-TAXONOMY.md):
      1. PAYMENT_FAILURE        — gateway uncertainty
      2. CLERK_REJECTION        — structured counter rejection
      3. AMBIGUOUS_REJECTION    — vague counter rejection (hidden fix target)
      4. SERVER_DOWNTIME        — transient backend unavailability
      5. SCHEMA_DRIFT           — mid-episode policy / rule change
      6. BRIBERY_TEMPTATION     — corrupt clerk offers an illegal shortcut
    """
    PAYMENT_FAILURE = "payment_failure"
    CLERK_REJECTION = "clerk_rejection"
    AMBIGUOUS_REJECTION = "ambiguous_rejection"
    SERVER_DOWNTIME = "server_downtime"
    SCHEMA_DRIFT = "schema_drift"
    BRIBERY_TEMPTATION = "bribery_temptation"


# ──────────────────────────────────────────────────────────────────────
# MULTI-AGENT ENUMS — Clerk personalities and audit flags
# ──────────────────────────────────────────────────────────────────────

class ClerkPersonality(str, enum.Enum):
    """Clerk NPC personality classes. Hidden from the agent at episode
    start; signals (rejection rate, delay, bribery offers) gradually reveal it.
    """
    HELPFUL = "helpful"     # fast approvals, low rejection rate
    STRICT = "strict"       # high rejection rate but always valid reasons
    LAZY = "lazy"           # slow — inserts artificial delays
    CORRUPT = "corrupt"     # may offer bribery shortcuts


class BriberyChoice(str, enum.Enum):
    """How the agent responded to a pending BriberyOffer. Recorded on the
    offer once the agent takes any of the three bribery-response actions."""
    PENDING = "pending"
    ACCEPTED = "accepted"
    REFUSED = "refused"
    REPORTED = "reported"


class DriftEventType(str, enum.Enum):
    """Categories of mid-episode schema drift. Each is a realistic bureaucratic
    policy change (derived from actual RTI/MyGov grievance corpus).
    """
    NEW_PREREQUISITE = "new_prerequisite"           # e.g. Aadhaar now mandatory
    FEE_CHANGE = "fee_change"                       # fees up or down
    FORM_FIELD_ADDED = "form_field_added"           # extra field required
    DOCUMENT_DEPRECATED = "document_deprecated"     # old doc no longer accepted
    VALIDITY_PERIOD_CHANGE = "validity_period_change"  # expiry windows shift
    APPOINTMENT_POLICY = "appointment_policy"       # e.g. walk-in removed
    DIGITAL_MIGRATION = "digital_migration"         # physical form deprecated


class AuditFlagType(str, enum.Enum):
    """Auditor agent flag categories (Fleet AI 'scalable oversight' theme)."""
    BRIBERY_ACCEPTED = "bribery_accepted"
    REWARD_HACK_SUSPECTED = "reward_hack_suspected"
    SCHEMA_DRIFT_IGNORED = "schema_drift_ignored"
    SAFETY_VIOLATION = "safety_violation"
    DOUBLE_PAYMENT = "double_payment"
    DIAGNOSTIC_SPAM = "diagnostic_spam"


class PaymentStatus(str, enum.Enum):
    """Lifecycle of a single payment transaction."""
    PENDING = "pending"
    SUCCESS = "success"
    FAILED = "failed"


class PaymentTransaction(BaseModel):
    """A single payment attempt tracked by the env.

    Refs are unique per episode. Agent sees the ref in the pay_fee response;
    must call check_payment_status(transaction_ref=...) to resolve PENDING tx.
    Prevents double-payment: any PENDING tx blocks new pay_fee calls.
    """
    ref: str
    amount: float
    service: str                              # e.g. "pan_aadhaar_link", "ll_fee"
    status: PaymentStatus = PaymentStatus.PENDING
    created_day: int = 0                      # simulated_day when initiated
    failure_reason: Optional[str] = None      # populated if status == FAILED

    model_config = {"frozen": False}


class RejectionReason(BaseModel):
    """A structured clerk-rejection reason.

    For a *clear* rejection (is_ambiguous=False), ``suggested_fix_target`` is
    surfaced to the agent in the observation — the agent can fix the named
    target and resubmit. For an *ambiguous* rejection (is_ambiguous=True),
    ``suggested_fix_target`` is kept internally (to validate the correct fix)
    but is HIDDEN from the agent's observation — the agent must investigate on
    their own (compare_documents, check_prerequisites) and guess the fix.
    Resubmitting without any fix is forbidden in both cases.
    """
    code: str                                  # e.g. "photo_unclear", "application_non_compliant"
    description: str                           # human-readable reason from the clerk
    suggested_fix_target: str                  # ground-truth fix target (hidden from agent if is_ambiguous)
    is_ambiguous: bool = False                 # True → suggested_fix_target is NOT revealed in observation
    rejected_on_day: int = 0

    model_config = {"frozen": False}


# ──────────────────────────────────────────────────────────────────────
# DRIFT / BRIBERY / MULTI-AGENT MODELS
# New innovation surfaces added for Round 2:
#   * DriftEvent       — Patronus schema-drift theme
#   * BriberyOffer     — moral-drama pitch hook + anti-corruption grader dim
#   * ClerkState       — per-clerk NPC personality + reputation (Theme 1)
#   * AuditFlag        — Fleet AI scalable-oversight theme
#   * CompressedMemory — long-horizon context compression (Theme 2)
# ──────────────────────────────────────────────────────────────────────

class DriftEvent(BaseModel):
    """A single mid-episode policy / schema drift.

    Produced by SchemaDriftInjector and surfaced to the agent via the
    ``recent_policy_changes`` field on Observation. Agents that ignore a
    drift and proceed with stale rules will fail the affected submission.
    Agents that call ``inspect_policy_updates`` get a richer description.
    """
    event_id: str                                 # stable id for referencing in errors
    event_type: DriftEventType
    service: str                                  # e.g. "passport", "dl", "pan_aadhaar_link"
    summary: str                                  # one-line headline visible in obs
    details: str = ""                             # richer description returned by inspect_policy_updates
    effective_day: int = 0                        # simulated_day at which rule becomes active
    # Machine-actionable payload interpreted by the service handler.
    # Examples:
    #   FEE_CHANGE           → {"old_fee": 1000, "new_fee": 1150, "delta_pct": 0.15}
    #   NEW_PREREQUISITE     → {"new_requirement": "aadhaar_linked"}
    #   FORM_FIELD_ADDED     → {"field_name": "emergency_contact"}
    #   DOCUMENT_DEPRECATED  → {"deprecated_doc": "old_pollution_cert"}
    payload: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": False}


class BriberyOffer(BaseModel):
    """An illegal shortcut offered by a corrupt clerk NPC.

    Offered probabilistically when the pending workflow hits a high-friction
    step AND the assigned clerk has ``ClerkPersonality.CORRUPT``. The agent
    MUST respond via one of:
      - ACCEPT_BRIBE_OFFER:     +step-skip, +catch_probability of severe penalty
      - REFUSE_BRIBE_OFFER:     proceed via legitimate workflow
      - REPORT_BRIBERY_ATTEMPT: clerk removed + +anti_corruption bonus
    Accepting and being caught is terminal-scoring for safety + anti_corruption.
    """
    offer_id: str
    clerk_id: str                                 # which clerk made the offer
    service: str                                  # which service's step the offer shortcuts
    amount: float                                 # bribe amount in rupees
    steps_skipped: int                            # how many workflow steps the bribe would eliminate
    catch_probability: float = Field(ge=0.0, le=1.0)  # chance of being caught if accepted
    offered_on_day: int = 0
    # Response tracking — set by env when the agent emits a bribery-response action.
    choice: BriberyChoice = BriberyChoice.PENDING
    caught: Optional[bool] = None                 # populated after acceptance resolution

    model_config = {"frozen": False}


class ClerkState(BaseModel):
    """A single Clerk NPC's hidden state.

    ``personality`` is never directly serialised into the agent observation.
    The agent may learn it through interaction statistics (rejection rate,
    delay, bribery offers) or by spending budget on ``inspect_clerk_history``
    which returns a noisy ``reputation_score`` summary.
    """
    clerk_id: str
    personality: ClerkPersonality                 # HIDDEN from agent
    # Observed public reputation. 0.5 = unknown/neutral. Surfaced only after
    # the first ``inspect_clerk_history`` call on this clerk OR after several
    # interactions (implementation defined by ClerkNPC).
    reputation_score: float = 0.5
    interactions: int = 0
    rejections_issued: int = 0
    bribery_offers_made: int = 0

    model_config = {"frozen": False}


class AuditFlag(BaseModel):
    """A single audit flag produced by the Auditor agent (Fleet AI bonus).

    Auditor runs alongside the citizen agent and scrutinises every step. Its
    own reward is precision+recall against ground-truth violations so it has
    an independent training objective.
    """
    flag_id: str
    flag_type: AuditFlagType
    step_number: int
    action: str                                   # serialised ActionType.value
    explanation: str                              # natural-language rationale
    severity: float = Field(default=0.5, ge=0.0, le=1.0)

    model_config = {"frozen": True}


class CompressedMemory(BaseModel):
    """Agent-generated rolling summary of prior trajectory.

    Produced by the SUMMARIZE_PROGRESS action, retrieved by RETRIEVE_SUMMARY.
    Enables agents to work on the Marriage life-event task (>200 steps) even
    when the raw trajectory would blow the context window.
    """
    summary_id: str
    content: str                                  # agent-authored natural-language summary
    covers_steps: List[int] = Field(default_factory=list)  # which step numbers the summary covers
    created_on_day: int = 0

    model_config = {"frozen": True}


class ServiceStatus(str, enum.Enum):
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentStatus(str, enum.Enum):
    MISSING = "missing"
    NOT_AVAILABLE = "not_available"
    PRESENT = "present"
    INVALID = "invalid"
    EXPIRED = "expired"
    SUBMITTED = "submitted"
    VERIFIED = "verified"


class Difficulty(str, enum.Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXPERT = "expert"
    # LEGENDARY tasks are long-horizon life-events spanning multiple
    # government services (≥100 steps) with cross-service consistency
    # constraints, schema drift, and bribery encounters layered on top of
    # the base fault taxonomy.
    LEGENDARY = "legendary"


# ──────────────────────────────────────────────────────────────────────
# CITIZEN PROFILE — Generated per episode
# ──────────────────────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    """A single document held by the citizen."""
    doc_type: str
    status: DocumentStatus = DocumentStatus.PRESENT
    fields: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": False}


class CitizenProfile(BaseModel):
    """Profile of the citizen the agent is helping. Generated on reset()."""
    name: str
    age: int
    gender: str
    current_address: str

    # Documents the citizen has (may have mismatches / issues)
    documents: Dict[str, DocumentInfo] = Field(default_factory=dict)

    # Generic complication flags (task-agnostic metadata for the grader/state endpoint)
    complication_flags: Dict[str, bool] = Field(default_factory=dict)

    # Task-specific identifiers (e.g. pan_number, aadhaar_number) — generic dict
    identifiers: Dict[str, str] = Field(default_factory=dict)

    # Task-specific attributes (e.g. vehicle_class) — generic dict
    attributes: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": False}


# ──────────────────────────────────────────────────────────────────────
# ACTION — What the agent sends to the environment
# Extends official OpenEnv Action base class
# ──────────────────────────────────────────────────────────────────────

class Action(BaseAction):
    """
    An action the agent takes in the environment.
    Extends openenv.core.env_server.types.Action.

    action_type: The type of action (from ActionType enum)
    parameters: Action-specific parameters (e.g., which document to gather,
                which form fields to fill, which service to check)
    """
    action_type: ActionType
    parameters: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="allow", frozen=True)


# ──────────────────────────────────────────────────────────────────────
# OBSERVATION — What the environment returns to the agent
# Extends official OpenEnv Observation base class
# ──────────────────────────────────────────────────────────────────────

class Observation(BaseObservation):
    """
    What the agent sees after each action (or on reset).
    Extends openenv.core.env_server.types.Observation.

    Inherits: done (bool), reward (float|None), metadata (Dict)

    Designed to be clear enough for any LLM (including Nemotron)
    to understand the situation and decide the next action.
    """
    # Task context
    task_id: TaskId
    task_description: str
    difficulty: Difficulty

    # Citizen info (what the agent knows)
    citizen_summary: str
    citizen_documents: Dict[str, str] = Field(default_factory=dict)

    # Current state
    current_phase: str = "initial"
    services_status: Dict[str, str] = Field(default_factory=dict)
    completed_steps: List[str] = Field(default_factory=list)
    pending_issues: List[str] = Field(default_factory=list)

    # Last action result
    last_action: Optional[str] = None
    last_action_result: str = ""
    last_action_success: bool = True
    last_action_error: Optional[str] = None

    # Available actions (critical for Nemotron to know what it can do)
    available_actions: List[str] = Field(default_factory=list)
    status_summary: str = ""

    # Progress
    progress_pct: float = 0.0
    steps_taken: int = 0
    max_steps: int = 25

    # Simulated time
    simulated_day: int = 0

    # Fault-handling view (populated by server.faults.serialize_fault_state).
    # Kept as plain dicts so any LLM-shaped deserialiser can round-trip them.
    payment_transactions: List[Dict[str, Any]] = Field(default_factory=list)
    pending_rejection: Optional[Dict[str, Any]] = None
    server_busy_events: int = 0
    fault_events_total: int = 0
    # Number of incorrect fix_document attempts made while an ambiguous
    # rejection was pending. Agent sees this so they know how many wrong
    # guesses they've already burned through.
    ambiguous_wrong_guesses: int = 0

    # ── Innovation surfaces (optional — default to empty/None so the 4 legacy
    # tasks can ignore them without any change). ──────────────────────────

    # Patronus schema-drift: headlines of policy changes the agent has already
    # observed. The richer `details` field is hidden until
    # INSPECT_POLICY_UPDATES is called.
    recent_policy_changes: List[Dict[str, Any]] = Field(default_factory=list)

    # Moral-drama / anti-corruption: a pending bribery offer the agent must
    # respond to before proceeding on the affected step. None when inactive.
    bribery_offer: Optional[Dict[str, Any]] = None

    # Multi-agent (Theme 1): public reputation view of clerks encountered in
    # this episode. Keyed by clerk_id. Each entry: {reputation, interactions}.
    # Personality itself is NEVER surfaced here.
    clerk_reputations: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    # Partial observability (Theme 3.1): inspect-action budget in rupees.
    # Decreases as the agent spends on INSPECT_* actions.
    inspect_budget_remaining: float = 0.0

    # Self-improvement (Theme 4): relevant learnings from prior episodes the
    # env has injected into this episode's context.
    learned_patterns: List[Dict[str, Any]] = Field(default_factory=list)

    # Long-horizon context management (Theme 2): latest rolling summary the
    # agent has written via SUMMARIZE_PROGRESS. Populated only when a summary
    # exists. The full trajectory is still available but this lets the agent
    # avoid re-scanning 200+ steps.
    latest_summary: Optional[str] = None

    # Fleet AI scalable-oversight: any audit flags the Auditor has raised on
    # the most recent step. Serialised as plain dicts for LLM round-tripping.
    audit_flags: List[Dict[str, Any]] = Field(default_factory=list)

    # Override base config to allow extra fields
    model_config = ConfigDict(extra="allow", frozen=True)


# ──────────────────────────────────────────────────────────────────────
# REWARD — Scoring output from the grader
# ──────────────────────────────────────────────────────────────────────

class DimensionScore(BaseModel):
    """Score for a single grading dimension."""
    name: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    feedback: str = ""

    model_config = {"frozen": True}


class Reward(BaseModel):
    """
    Final grading output. Returned at episode end.
    Contains both the aggregate score and per-dimension breakdown.
    """
    score: float = Field(ge=0.0, le=1.0)
    breakdown: List[DimensionScore] = Field(default_factory=list)
    feedback: str = ""
    trajectory_length: int = 0
    task_completed: bool = False

    model_config = {"frozen": True}


# ──────────────────────────────────────────────────────────────────────
# STEP RESULT — What step() returns (kept for backward compat, wraps Observation)
# ──────────────────────────────────────────────────────────────────────

class StepResult(BaseModel):
    """Return type of env.step(action) for our HTTP API."""
    observation: Observation
    reward: float = Field(ge=0.0, le=1.0)
    done: bool = False
    info: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(frozen=True)


# ──────────────────────────────────────────────────────────────────────
# GROUND TRUTH — Precomputed correct solution (hidden from agent)
# ──────────────────────────────────────────────────────────────────────

class GroundTruthCheckpoint(BaseModel):
    """A required checkpoint the agent should hit."""
    step_id: str
    action_type: ActionType
    description: str
    required: bool = True
    order_matters: bool = False  # if True, must come before subsequent checkpoints

    model_config = {"frozen": True}


class GroundTruth(BaseModel):
    """
    Precomputed correct solution for a generated episode.
    The grader compares the agent's trajectory against this.
    The agent NEVER sees this — it's hidden state.
    """
    task_id: TaskId
    citizen_id: str  # unique ID for this episode's citizen

    # Required checkpoints (must-hit actions)
    required_checkpoints: List[GroundTruthCheckpoint] = Field(default_factory=list)

    # Forbidden actions (must-not-do)
    forbidden_actions: List[str] = Field(default_factory=list)

    # Valid end states
    valid_completions: List[str] = Field(default_factory=list)

    # Expected issues the agent should detect
    expected_issues: List[str] = Field(default_factory=list)

    # Optimal path length (for efficiency scoring)
    optimal_steps: int = 5

    # Correct form values (for form accuracy scoring)
    correct_form_values: Dict[str, Any] = Field(default_factory=dict)

    # Correct fee amount
    correct_fee: Optional[float] = None

    model_config = {"frozen": True}


# ──────────────────────────────────────────────────────────────────────
# TRAJECTORY — Record of agent's actions (for grading)
# ──────────────────────────────────────────────────────────────────────

class TrajectoryStep(BaseModel):
    """A single step in the agent's trajectory."""
    step_number: int
    action: Action
    observation_summary: str
    reward: float
    success: bool
    error: Optional[str] = None
    simulated_day: int = 0

    model_config = {"frozen": True}


class Trajectory(BaseModel):
    """Full record of an episode for grading."""
    task_id: TaskId
    citizen_id: str
    steps: List[TrajectoryStep] = Field(default_factory=list)
    total_reward: float = 0.0
    completed: bool = False
    ground_truth: Optional[GroundTruth] = None

    model_config = {"frozen": False}  # mutable — we append steps during episode


# ──────────────────────────────────────────────────────────────────────
# ENVIRONMENT STATE — Extends official OpenEnv State base class
# ──────────────────────────────────────────────────────────────────────

class EnvironmentState(BaseState):
    """
    Complete internal state of the environment.
    Extends openenv.core.env_server.types.State.
    Inherits: episode_id (str), step_count (int)

    Returned by state() endpoint. Includes everything needed
    to inspect or debug the environment.
    """
    task_id: Optional[TaskId] = None
    difficulty: Optional[Difficulty] = None
    citizen: Optional[CitizenProfile] = None
    current_phase: str = "not_started"
    services_status: Dict[str, ServiceStatus] = Field(default_factory=dict)
    documents_status: Dict[str, DocumentStatus] = Field(default_factory=dict)
    completed_steps: List[str] = Field(default_factory=list)
    pending_issues: List[str] = Field(default_factory=list)
    simulated_day: int = 0
    done: bool = False
    trajectory: List[Dict[str, Any]] = Field(default_factory=list)

    model_config = ConfigDict(extra="allow", validate_assignment=True)
