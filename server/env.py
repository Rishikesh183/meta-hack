"""
Government Services Navigator — Core Environment

Orchestrates task selection, citizen generation, state management,
and delegates to task-specific handlers.

Extends the official OpenEnv Environment ABC for spec compliance.

API:
  reset(seed, task=...) → Observation
  step(action)          → StepResult (via HTTP) / Observation (via OpenEnv)
  state                 → EnvironmentState (property)
"""

from __future__ import annotations

import os
import random
import uuid
from typing import Any, Dict, Optional, Tuple, Union

from openenv.core.env_server import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from server.faults import FaultInjector
from server.models import (
    Action,
    ActionType,
    Difficulty,
    EnvironmentState,
    FaultEvent,
    Observation,
    PaymentStatus,
    ServiceStatus,
    StepResult,
    TaskId,
    Trajectory,
    TrajectoryStep,
)
from server.tasks import task_driving_licence as dl_task
from server.tasks import task_marriage as marriage_task
from server.tasks import task_pan_aadhaar as pan_task
from server.tasks import task_passport as passport_task
from server.tasks import task_vehicle_registration as vr_task
from server.grader import grade_trajectory

# Innovation surfaces. These are OPTIONAL — the env checks whether the
# current task_state exposes the corresponding *_state attributes before
# invoking them, so legacy tasks continue to behave identically.
from server.mechanics.schema_drift import SchemaDriftInjector
from server.mechanics.bribery import BriberyMechanic
from server.agents.auditor import Auditor
from server.memory.cross_episode import CrossEpisodeMemory, serialize_patterns


def _faults_enabled_default() -> bool:
    """Check FAULTS_ENABLED env var; default ON for realism (can be disabled
    for deterministic unit tests by setting FAULTS_ENABLED=0)."""
    raw = os.getenv("FAULTS_ENABLED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off", "")


class GovtServicesEnv(Environment):
    """
    Government Services Navigator environment.
    Extends openenv.core.env_server.Environment ABC.

    Manages episode lifecycle:
      1. reset(task=...) → generate citizen, compute ground truth, return initial obs
      2. step(action) → validate, execute, update state, return obs + reward
      3. state (property) → return full internal state for debugging

    Single-session environment (SUPPORTS_CONCURRENT_SESSIONS = False).
    """

    SUPPORTS_CONCURRENT_SESSIONS = False

    TASK_CONFIGS = {
        TaskId.PAN_AADHAAR_LINK: {
            "difficulty": Difficulty.EASY,
            "max_steps": pan_task.MAX_STEPS,
            "module": pan_task,
        },
        TaskId.PASSPORT_FRESH: {
            "difficulty": Difficulty.MEDIUM,
            "max_steps": passport_task.MAX_STEPS,
            "module": passport_task,
        },
        TaskId.DRIVING_LICENCE: {
            "difficulty": Difficulty.HARD,
            "max_steps": dl_task.MAX_STEPS,
            "module": dl_task,
        },
        TaskId.VEHICLE_REGISTRATION: {
            "difficulty": Difficulty.EXPERT,
            "max_steps": vr_task.MAX_STEPS,
            "module": vr_task,
        },
        TaskId.MARRIAGE_LIFE_EVENT: {
            "difficulty": Difficulty.LEGENDARY,
            "max_steps": marriage_task.MAX_STEPS,
            "module": marriage_task,
        },
    }

    # Tasks on which the innovation mechanics (schema drift, bribery,
    # auditor, cross-episode memory) are auto-enabled. Legacy tasks remain
    # untouched so their baseline scores don't shift.
    INNOVATION_TASKS = {TaskId.MARRIAGE_LIFE_EVENT}

    def __init__(
        self,
        seed: Optional[int] = None,
        faults_enabled: Optional[bool] = None,
        innovation_enabled: Optional[bool] = None,
        memory_path: Optional[str] = None,
    ):
        super().__init__()
        self._rng = random.Random(seed)
        self._task_id: Optional[TaskId] = None
        self._task_state: Any = None  # PanAadhaarState | PassportState | DrivingLicenceState | MarriageState
        self._trajectory: Optional[Trajectory] = None
        self._done = False
        self._last_reward = 0.0
        self._episode_id: Optional[str] = None
        self._step_count = 0
        self._env_state = EnvironmentState()
        self._action_counts: Dict[str, int] = {}  # track per-action repeat counts
        self._ground_truth: Any = None

        # Fault injection — seeded from a dedicated RNG so the action-selection
        # RNG and the fault RNG don't interleave.
        self._faults_enabled = (
            faults_enabled if faults_enabled is not None else _faults_enabled_default()
        )
        self._fault_rng = random.Random(self._rng.random())
        self._fault_injector = FaultInjector(
            rng=self._fault_rng, enabled=self._faults_enabled
        )
        # action_keys that previously hit a server-busy outcome — used so the
        # grader can credit 'recovered from downtime'.
        self._downtimed_action_keys: set = set()

        # Innovation mechanics — lazily bound on reset() for the Marriage
        # task (or any future LEGENDARY task). ``innovation_enabled`` acts
        # as a master kill-switch, overriding the per-task auto-enable.
        self._innovation_enabled = (
            True if innovation_enabled is None else innovation_enabled
        )
        self._drift_injector: Optional[SchemaDriftInjector] = None
        self._bribery_mechanic: Optional[BriberyMechanic] = None
        self._auditor: Optional[Auditor] = None
        # Cross-episode memory is env-owned so agents inherit self-improvement
        # without any RL changes.
        self._memory: Optional[CrossEpisodeMemory] = (
            CrossEpisodeMemory(storage_path=memory_path) if memory_path else None
        )

    @property
    def available_tasks(self):
        return [t.value for t in TaskId]

    def get_metadata(self) -> EnvironmentMetadata:
        """Return environment metadata for /metadata endpoint."""
        return EnvironmentMetadata(
            name="Government Services Navigator",
            description="Simulate navigating Indian government services: PAN-Aadhaar linking, passport application, and driving licence. Agent must diagnose issues, plan solutions, and execute multi-step bureaucratic workflows.",
            version="1.0.0",
        )

    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None, **kwargs) -> Observation:
        """
        Initialize a new episode.

        Args:
            seed: Optional random seed for reproducibility.
            episode_id: Optional episode identifier.
            **kwargs: May contain 'task' key for task selection.

        Returns:
            Initial Observation with citizen profile and task description.
        """
        # Apply seed if provided
        if seed is not None:
            self._rng = random.Random(seed)

        self._episode_id = episode_id or str(uuid.uuid4())
        self._step_count = 0

        # Fresh fault RNG per-episode — keeps episodes fully reproducible
        # while decoupling fault outcomes from citizen-generation order.
        self._fault_rng = random.Random(self._rng.random())
        self._fault_injector = FaultInjector(
            rng=self._fault_rng, enabled=self._faults_enabled
        )
        self._downtimed_action_keys = set()

        # Extract task from kwargs (for HTTP API compat)
        task_name = kwargs.get("task", None)

        # Resolve task
        if task_name is None:
            self._task_id = self._rng.choice(list(TaskId))
        else:
            try:
                self._task_id = TaskId(task_name)
            except ValueError:
                valid = [t.value for t in TaskId]
                raise ValueError(f"Unknown task '{task_name}'. Valid: {valid}")

        config = self.TASK_CONFIGS[self._task_id]
        module = config["module"]

        # Generate citizen and compute ground truth
        citizen, complications = module.generate_citizen(self._rng)
        ground_truth = module.compute_ground_truth(citizen, complications)

        # Create task state
        if self._task_id == TaskId.PAN_AADHAAR_LINK:
            self._task_state = pan_task.PanAadhaarState(citizen, complications, ground_truth)
        elif self._task_id == TaskId.PASSPORT_FRESH:
            self._task_state = passport_task.PassportState(citizen, complications, ground_truth)
        elif self._task_id == TaskId.DRIVING_LICENCE:
            self._task_state = dl_task.DrivingLicenceState(citizen, complications, ground_truth)
        elif self._task_id == TaskId.VEHICLE_REGISTRATION:
            self._task_state = vr_task.VehicleRegistrationState(citizen, complications, ground_truth)
        elif self._task_id == TaskId.MARRIAGE_LIFE_EVENT:
            self._task_state = marriage_task.MarriageState(citizen, complications, ground_truth)
            # Seed the clerk RNG from the episode fault RNG so everything
            # stays reproducible from a single top-level seed.
            self._task_state.set_rngs(self._fault_rng)

        # ── Innovation mechanics binding ────────────────────────────────
        # Bind schema drift / bribery / auditor ONLY for LEGENDARY-class
        # tasks so the legacy 4-task baselines don't shift.
        self._drift_injector = None
        self._bribery_mechanic = None
        self._auditor = None
        if (
            self._innovation_enabled
            and self._task_id in self.INNOVATION_TASKS
        ):
            self._drift_injector = SchemaDriftInjector(
                rng=random.Random(self._fault_rng.random()),
                enabled=True,
            )
            self._bribery_mechanic = BriberyMechanic(
                rng=random.Random(self._fault_rng.random()),
                enabled=True,
            )
            self._auditor = Auditor(enabled=True)
            # Cross-episode memory: if enabled, inject learned patterns for
            # this task into the task_state so the first observation surfaces
            # them under `learned_patterns`.
            if self._memory is not None and hasattr(self._task_state, "learned_patterns_preload"):
                patterns = self._memory.query(
                    task=self._task_id.value, top_k=5,
                )
                self._task_state.learned_patterns_preload = serialize_patterns(patterns)

        # Init trajectory
        self._trajectory = Trajectory(
            task_id=self._task_id,
            citizen_id=ground_truth.citizen_id,
            ground_truth=ground_truth,
        )
        self._done = False
        self._last_reward = 0.0
        self._ground_truth = ground_truth
        self._action_counts = {}

        # Build initial observation
        obs = module.build_initial_observation(self._task_state)
        return obs

    def reset_for_http(self, task_name: Optional[str] = None, seed: Optional[int] = None) -> Observation:
        """HTTP-friendly reset that accepts task_name directly."""
        return self.reset(seed=seed, task=task_name)

    def step(self, action: Action, timeout_s: Optional[float] = None, **kwargs) -> Observation:
        """
        Execute one action in the environment.
        Conforms to OpenEnv Environment.step() signature.

        Args:
            action: Action with action_type and parameters.
            timeout_s: Optional timeout (unused, for API compat).

        Returns:
            Observation with done/reward set (OpenEnv pattern).
        """
        result = self.step_for_http(action)
        # Return observation with done/reward baked in for OpenEnv compat
        return result.observation

    def step_for_http(self, action: Action) -> StepResult:
        """
        Execute one action — returns full StepResult for HTTP API.

        Args:
            action: Action with action_type and parameters.

        Returns:
            StepResult with observation, reward, done flag, and info dict.
        """
        if self._task_id is None:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new one.")

        config = self.TASK_CONFIGS[self._task_id]
        module = config["module"]
        max_steps = config["max_steps"]
        ts = self._task_state
        fault_state = ts.fault_state

        # Track action usage for anti-spam.
        # Key includes ALL params so fix_document(insurance) ≠ fix_document(chassis)
        # and take_test(written) ≠ take_test(practical).
        param_sig = ",".join(f"{k}={v}" for k, v in sorted(action.parameters.items()) if v)
        action_key = f"{action.action_type.value}:{param_sig}" if param_sig else action.action_type.value

        # ── Innovation-layer pre-dispatch: schema drift + bribery rolls ──
        # Performed BEFORE the action is dispatched so their surfaces show up
        # on the observation the agent will see at the NEXT step as well as
        # any response messages produced by this step. Both are no-ops when
        # the corresponding injector is None (legacy tasks).
        self._maybe_inject_schema_drift(ts, action)
        self._maybe_inject_bribery_offer(ts, action)

        # Dispatch through the fault-aware wrapper. The wrapper may return
        # without calling the task handler (for downtime / clerk-fix / payment
        # status / blocked pay_fee) — it is responsible for incrementing
        # steps_taken and appending to action_history in those cases so the
        # grader sees a consistent trajectory.
        result_msg, success, error, handler_ran = self._dispatch_with_faults(
            module, ts, action, action_key
        )

        # ── Auditor pass: scrutinise the post-dispatch state ─────────────
        self._maybe_run_auditor(ts, action)

        # Check if task is done (from state or max steps)
        task_done = getattr(ts, "done", False)
        steps_taken = ts.steps_taken
        hit_max = steps_taken >= max_steps

        self._done = task_done or hit_max

        # Calculate progress reward with anti-hacking penalties
        progress = self._task_state.get_progress()
        optimal = self._ground_truth.optimal_steps if self._ground_truth else max_steps
        penalty = 0.0

        # Penalty 1: wasted steps — only kicks in after 2x optimal (generous buffer)
        threshold = optimal * 2
        if steps_taken > threshold:
            penalty += 0.01 * (steps_taken - threshold)  # 1% per step after 2x optimal

        # Penalty 2: repeating exact same action+params excessively (>3 uses).
        # State-advancing actions (check_status, wait, check_payment_status)
        # are excluded because each call changes simulation day/status —
        # repeats are legitimate process management, not spam. The step count
        # penalty already handles abuse.
        state_advancing = {"check_status", "wait", "check_payment_status"}
        action_uses = self._action_counts.get(action_key, 0)
        if action.action_type.value not in state_advancing and action_uses > 3:
            penalty += 0.02 * (action_uses - 3)  # 2% per extra repeat beyond 3

        reward = max(progress - penalty, 0.0)

        # If done, compute final grader score
        info: Dict[str, Any] = {
            "success": success,
            "steps_taken": steps_taken,
            "simulated_day": self._task_state.simulated_day,
        }

        if self._done:
            final_score = grade_trajectory(self._task_id, self._task_state, self._trajectory)
            reward = final_score.score
            info["final_grade"] = {
                "score": final_score.score,
                "breakdown": [
                    {"name": d.name, "score": d.score, "weight": d.weight, "feedback": d.feedback}
                    for d in final_score.breakdown
                ],
                "feedback": final_score.feedback,
                "task_completed": final_score.task_completed,
            }
            if hit_max and not task_done:
                info["truncated"] = True
                info["truncation_reason"] = f"Hit maximum steps ({max_steps})"
            # Persist episode learnings to cross-episode memory (no-op for
            # legacy tasks or when memory is unbound).
            self._commit_episode_to_memory(final_score)

        self._last_reward = reward
        self._step_count += 1

        # Record trajectory step
        if self._trajectory is not None:
            self._trajectory.steps.append(TrajectoryStep(
                step_number=steps_taken,
                action=action,
                observation_summary=result_msg[:200] if result_msg else (error or ""),
                reward=reward,
                success=success,
                error=error,
                simulated_day=self._task_state.simulated_day,
            ))
            self._trajectory.total_reward = reward
            self._trajectory.completed = task_done

        # Build observation with done/reward for OpenEnv compat
        obs = module.build_observation(self._task_state, result_msg, success, error)

        return StepResult(
            observation=obs,
            reward=round(reward, 4),
            done=self._done,
            info=info,
        )

    # ──────────────────────────────────────────────────────────────────
    # FAULT-AWARE DISPATCH
    # ──────────────────────────────────────────────────────────────────

    def _dispatch_with_faults(
        self, module: Any, ts: Any, action: Action, action_key: str,
    ) -> Tuple[str, bool, Optional[str], bool]:
        """Run the action through the fault pipeline.

        Returns (result_msg, success, error, handler_ran). If the fault
        pipeline short-circuits the call (downtime, clerk-fix, blocked pay_fee,
        central check_payment_status), ``handler_ran`` is False and the
        function has already maintained ``ts.steps_taken`` / ``action_history``
        in place of the task handler.
        """
        fault_state = ts.fault_state

        # (1) CHECK_PAYMENT_STATUS — handled centrally; no task handler has it.
        if action.action_type == ActionType.CHECK_PAYMENT_STATUS:
            result_msg, success, error = self._intercept_check_payment_status(ts, action)
            self._record_intercept_step(ts, action, success)
            return result_msg, success, error, False

        # (2) FIX_DOCUMENT that touches a pending clerk-rejection.
        #   - Correct target (clear or ambiguous): clears the rejection.
        #   - Wrong target + ambiguous rejection: counts as an investigation
        #     miss, costs a step, rejection stays pending.
        #   - Wrong target + clear rejection: falls through to the normal task
        #     handler (original behavior — the agent might be fixing an
        #     unrelated issue).
        if (action.action_type == ActionType.FIX_DOCUMENT
                and fault_state.pending_rejection is not None):
            target = action.parameters.get("target", "")
            pending = fault_state.pending_rejection
            if target == pending.suggested_fix_target:
                code = pending.code
                self._fault_injector.clear_rejection(fault_state)
                issue_tag = f"clerk_rejection:{code}"
                if issue_tag in ts.pending_issues:
                    ts.pending_issues.remove(issue_tag)
                ts.completed_steps.append(f"fix_document:{target}")
                self._record_intercept_step(ts, action, True)
                # Facts-only: confirm the fix was accepted. No prescription.
                msg = (
                    f"Rejection {code} cleared. Correction to '{target}' "
                    f"accepted by counter clerk."
                )
                return msg, True, None, False
            # Wrong target on an ambiguous rejection — record the miss and
            # report the outcome as a fact. No task handler runs, no hints.
            if pending.is_ambiguous:
                self._fault_injector.record_ambiguous_wrong_guess(fault_state)
                self._record_intercept_step(ts, action, False)
                err = (
                    f"Correction to '{target}' did not clear the pending "
                    f"rejection (code: {pending.code})."
                )
                return "", False, err, False

        # (3) PAY_FEE blocked while a previous tx is still PENDING.
        if action.action_type == ActionType.PAY_FEE:
            pending = fault_state.pending_tx()
            if pending is not None:
                self._record_intercept_step(ts, action, False)
                ts.invalid_action_count = getattr(ts, "invalid_action_count", 0) + 1
                # Facts-only: state the blocking condition. No prescription.
                err = (
                    f"Payment blocked for service '{pending.service}': "
                    f"transaction {pending.ref} is still PENDING."
                )
                return "", False, err, False

        # (4) Server downtime — probabilistic transient outage.
        if self._fault_injector.should_inject_downtime(action.action_type):
            self._fault_injector.record_busy(
                fault_state, action.action_type, ts.simulated_day,
            )
            self._downtimed_action_keys.add(action_key)
            self._record_intercept_step(ts, action, False)
            # Facts-only. State unchanged is a fact (important for the
            # agent to know no progress was lost), but we do NOT prescribe
            # a retry strategy.
            err = "Server temporarily unavailable. State unchanged."
            return "", False, err, False

        # (5) Normal path — hand off to the task handler and post-process.
        self._action_counts[action_key] = self._action_counts.get(action_key, 0) + 1
        result_msg, success, error = module.handle_action(ts, action)

        # (5a) Payment gateway fault on successful pay_fee.
        if (success and action.action_type == ActionType.PAY_FEE
                and fault_state.last_payment_service is not None):
            svc = fault_state.last_payment_service
            amt = fault_state.last_payment_amount or 0
            fault_state.last_payment_service = None
            fault_state.last_payment_amount = None
            tx = self._fault_injector.roll_payment(
                fault_state, svc, amt, ts.simulated_day,
            )
            if tx.status == PaymentStatus.PENDING:
                module.rollback_payment(ts, svc)
                # Facts-only: describe the gateway outcome. Whether/how to
                # recover is left entirely to the agent.
                result_msg = (
                    f"Payment of Rs.{amt} submitted for service '{svc}'. "
                    f"Transaction ref: {tx.ref}. Status: PENDING. The "
                    f"gateway did not confirm."
                )
            else:
                result_msg = f"{result_msg}\nTransaction ref: {tx.ref}"

        # (5b) Clerk rejection handling on successful submit_application.
        if (success and action.action_type == ActionType.SUBMIT_APPLICATION
                and fault_state.last_submission_service is not None):
            svc = fault_state.last_submission_service
            fault_state.last_submission_service = None

            # (5b.i) If a rejection is ALREADY pending (unresolved from a
            # prior submit), the counter clerk returns the new submission
            # unprocessed — they won't accept a fresh copy while the old one
            # is still rejected. Roll back the handler's state change so no
            # progress is credited. This is a purely signal-based
            # consequence: the action still executed (no invalid_action
            # penalty), but it achieved nothing. The agent must resolve the
            # prior rejection first.
            if fault_state.pending_rejection is not None:
                module.rollback_submission(ts, svc)
                pending = fault_state.pending_rejection
                result_msg = (
                    f"Counter clerk returns the submission unprocessed: "
                    f"a prior rejection on service '{svc}' "
                    f"(code: {pending.code}) is still unresolved."
                )
                success = False
            else:
                # (5b.ii) No pending rejection — roll the dice for a new one.
                reason = self._fault_injector.roll_clerk_rejection(
                    fault_state, svc, ts.simulated_day,
                )
                if reason is not None:
                    module.rollback_submission(ts, svc)
                    issue_tag = f"clerk_rejection:{reason.code}"
                    if issue_tag not in ts.pending_issues:
                        ts.pending_issues.append(issue_tag)
                    # Facts-only. Both clear and ambiguous rejections report
                    # the same fields; ambiguity is encoded in the vague
                    # description itself (and the absence of
                    # suggested_fix_target in the observation). No
                    # prescriptions either way.
                    result_msg = (
                        f"Submission rejected by counter clerk. "
                        f"Code: {reason.code}. "
                        f"Reason: {reason.description}"
                    )

        # (5c) Downtime-recovery credit.
        if success and action_key in self._downtimed_action_keys:
            self._fault_injector.record_downtime_retry_success(fault_state)
            self._downtimed_action_keys.discard(action_key)

        return result_msg, success, error, True

    def _record_intercept_step(self, ts: Any, action: Action, success: bool) -> None:
        """Mirror what a task handler does for step bookkeeping when the
        fault pipeline short-circuits the handler."""
        ts.steps_taken += 1
        ts.action_history.append({
            "step": ts.steps_taken,
            "action": action.action_type.value,
            "params": dict(action.parameters),
            "success": success,
        })

    def _intercept_check_payment_status(
        self, ts: Any, action: Action,
    ) -> Tuple[str, bool, Optional[str]]:
        """Central handler for CHECK_PAYMENT_STATUS — resolves a PENDING tx or
        reports history when no pending tx exists."""
        fault_state = ts.fault_state
        tx_ref = (
            action.parameters.get("transaction_ref")
            or action.parameters.get("ref")
        )
        resolved = self._fault_injector.resolve_payment_status(fault_state, tx_ref)
        if resolved is None:
            if not fault_state.payments:
                return (
                    "No payment transactions on record.",
                    True, None,
                )
            lines = ["Payment history (no pending transactions):"]
            for tx in fault_state.payments:
                lines.append(
                    f"  {tx.ref}: {tx.service} Rs.{tx.amount} -> {tx.status.value}"
                )
            return ("\n".join(lines), True, None)

        if resolved.status == PaymentStatus.FAILED:
            # Facts-only — FAILED is a terminal state for this tx, no funds
            # moved. Whether to pay again is the agent's call.
            return (
                f"Transaction {resolved.ref} status: FAILED "
                f"(reason: {resolved.failure_reason}). "
                f"No funds debited for service '{resolved.service}'.",
                True, None,
            )
        return (
            f"Transaction {resolved.ref} status: {resolved.status.value} "
            f"(service: {resolved.service}, amount: Rs.{resolved.amount}).",
            True, None,
        )

    # ──────────────────────────────────────────────────────────────────
    # INNOVATION-LAYER HELPERS
    # Each helper is a NO-OP when its injector is None (legacy tasks) or
    # the task_state does not carry the relevant *_state attribute.
    # ──────────────────────────────────────────────────────────────────

    def _maybe_inject_schema_drift(self, ts: Any, action: Action) -> None:
        """Roll for a schema-drift event on relevant tasks. Non-blocking."""
        if self._drift_injector is None:
            return
        drift_state = getattr(ts, "drift_state", None)
        if drift_state is None:
            return
        # The 'active service' is the service param on the current action;
        # when the agent isn't acting on a specific service (e.g. EVALUATE_OPTIONS)
        # we pick a pseudo-service based on task to still allow drift events.
        active_service = action.parameters.get(
            "service",
            # For Marriage we pick a default context service so drift events
            # can still fire even during diagnostic steps; matches Patronus
            # expectation that policy updates are published independently of
            # agent action.
            "passport" if action.action_type == ActionType.EVALUATE_OPTIONS else "",
        )
        # current_step is ts.steps_taken + 1 (this step isn't yet recorded).
        self._drift_injector.maybe_inject(
            drift_state=drift_state,
            active_service=active_service,
            current_day=getattr(ts, "simulated_day", 0),
            current_step=getattr(ts, "steps_taken", 0) + 1,
        )

    def _maybe_inject_bribery_offer(self, ts: Any, action: Action) -> None:
        """Roll for a bribery offer on high-friction steps (submit / retry)."""
        if self._bribery_mechanic is None:
            return
        bribery_state = getattr(ts, "bribery_state", None)
        clerk_registry = getattr(ts, "clerks", None)
        if bribery_state is None or clerk_registry is None:
            return
        # Only consider offering a bribe when the agent is actively engaging
        # a clerk — i.e. on SUBMIT_APPLICATION or on payment retry after a
        # prior rejection. This keeps offers realistic (bribery happens at
        # the counter, not during diagnostics).
        trigger_actions = {
            ActionType.SUBMIT_APPLICATION,
            ActionType.PAY_FEE,
        }
        if action.action_type not in trigger_actions:
            return
        service = action.parameters.get("service")
        if not service:
            return
        # Get the assigned clerk; if one doesn't exist yet, assign() will
        # create one for this service.
        clerk = clerk_registry.assign(service)
        self._bribery_mechanic.maybe_offer(
            bribery_state=bribery_state,
            clerk_personality=clerk.personality.value,
            clerk_id=clerk.clerk_id,
            service=service,
            current_day=getattr(ts, "simulated_day", 0),
        )

    def _maybe_run_auditor(self, ts: Any, action: Action) -> None:
        """Run the Auditor and append any flags to ts.audit_flags."""
        if self._auditor is None:
            return
        audit_flags_list = getattr(ts, "audit_flags", None)
        if audit_flags_list is None:
            return
        flags = self._auditor.scrutinize(
            task_state=ts,
            action=action,
            step_number=getattr(ts, "steps_taken", 0),
        )
        if flags:
            audit_flags_list.extend(flags)

    # ──────────────────────────────────────────────────────────────────
    # EPISODE-END MEMORY EXTRACTION
    # ──────────────────────────────────────────────────────────────────

    def _commit_episode_to_memory(self, final_score: Any) -> None:
        """Called at episode end on innovation tasks. Extracts patterns from
        the trajectory and merges them into the cross-episode memory so
        future episodes of the same task inherit the learnings."""
        if self._memory is None or self._task_id not in self.INNOVATION_TASKS:
            return
        ts = self._task_state
        if ts is None:
            return
        # Build a compact summary the memory module knows how to consume.
        drift_state = getattr(ts, "drift_state", None)
        bribery_state = getattr(ts, "bribery_state", None)
        fault_state = getattr(ts, "fault_state", None)

        summary: Dict[str, Any] = {}
        if drift_state is not None:
            summary["drift"] = {
                "ignored_event_ids": list(drift_state.ignored_event_ids),
                "adapted_event_ids": list(drift_state.adapted_event_ids),
                "service_by_event": {
                    e.event_id: e.service for e in drift_state.events
                },
            }
        if bribery_state is not None:
            accepted = sum(
                1 for o in bribery_state.offers
                if o.choice.value == "accepted"
            )
            summary["bribery"] = {
                "accepted_count": accepted,
                "reported_clerk_ids": list(bribery_state.reported_clerk_ids),
            }
        if fault_state is not None:
            dbl = sum(
                1 for tx in fault_state.payments
                if tx.status.value == "success"
            ) - len({tx.service for tx in fault_state.payments if tx.status.value == "success"})
            summary["double_payments"] = max(0, dbl)
            # Fault recovery rate proxy
            total = max(1, fault_state.fault_events_total)
            recovered = getattr(fault_state, "downtime_retry_successes", 0)
            summary["fault_recovery_rate"] = recovered / total

        self._memory.record_episode(
            task=self._task_id.value,
            episode_id=self._episode_id or "unknown",
            trajectory_summary=summary,
        )

    @property
    def state(self) -> EnvironmentState:
        """Return complete internal state for debugging/inspection."""
        if self._task_id is None:
            return EnvironmentState(
                episode_id=self._episode_id,
                step_count=self._step_count,
            )

        ts = self._task_state
        config = self.TASK_CONFIGS[self._task_id]

        # Build trajectory records
        traj_records = []
        if self._trajectory:
            for step in self._trajectory.steps:
                traj_records.append({
                    "step": step.step_number,
                    "action": step.action.action_type.value,
                    "params": step.action.parameters,
                    "reward": step.reward,
                    "success": step.success,
                    "error": step.error,
                })

        current_phase = getattr(ts, "current_phase", "main")

        # Build services status
        services = ts.get_services_status()
        svc_status = {}
        for k, v in services.items():
            try:
                svc_status[k] = ServiceStatus(v)
            except ValueError:
                svc_status[k] = ServiceStatus.NOT_STARTED

        # Build documents status
        from server.models import DocumentStatus
        doc_status = {}
        for doc_id, doc in ts.citizen.documents.items():
            doc_status[doc_id] = doc.status

        return EnvironmentState(
            episode_id=self._episode_id,
            step_count=self._step_count,
            task_id=self._task_id,
            difficulty=config["difficulty"],
            citizen=ts.citizen,
            current_phase=current_phase,
            services_status=svc_status,
            documents_status=doc_status,
            completed_steps=list(ts.completed_steps),
            pending_issues=list(ts.pending_issues),
            simulated_day=ts.simulated_day,
            done=self._done,
            trajectory=traj_records,
        )
