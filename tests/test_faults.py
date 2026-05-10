"""
Fault-injection test suite.

Covers the three fault classes (payment gateway, clerk rejection, server
downtime) in isolation and as grader signals. All tests construct the env
with ``faults_enabled=True`` explicitly so they are independent of the
``FAULTS_ENABLED`` env var (conftest sets it to 0 by default).

Each test picks a seed that deterministically triggers the fault of interest
(verified empirically). If the upstream probability table is retuned these
seeds may need to be refreshed.
"""

from __future__ import annotations

import random

import pytest

from server.env import GovtServicesEnv
from server.faults import (
    CLERK_REJECTION_RATE,
    FaultInjector,
    FaultState,
    PAYMENT_FAILURE_RATE,
    SERVER_DOWNTIME_RATE,
)
from server.models import (
    Action,
    ActionType,
    PaymentStatus,
    TaskId,
)


def _action(action_type: str, **params) -> Action:
    return Action(action_type=ActionType(action_type), parameters=params)


# ──────────────────────────────────────────────────────────────────────
# UNIT — FaultInjector in isolation
# ──────────────────────────────────────────────────────────────────────

class TestFaultInjectorUnit:
    """Direct unit tests on FaultInjector + FaultState."""

    def test_disabled_never_injects(self):
        rng = random.Random(0)
        inj = FaultInjector(rng, enabled=False)
        fs = FaultState()
        for _ in range(100):
            assert inj.should_inject_downtime(ActionType.PAY_FEE) is False
            tx = inj.roll_payment(fs, "svc", 100, day=0)
            assert tx.status == PaymentStatus.SUCCESS
            assert inj.roll_clerk_rejection(fs, "svc", day=0) is None

    def test_downtime_probability_matches_rate(self):
        rng = random.Random(0)
        inj = FaultInjector(rng, enabled=True, downtime_rate=SERVER_DOWNTIME_RATE)
        hits = sum(
            inj.should_inject_downtime(ActionType.PAY_FEE) for _ in range(10_000)
        )
        observed = hits / 10_000
        # Allow a generous ±1% margin around the configured rate.
        assert abs(observed - SERVER_DOWNTIME_RATE) < 0.01

    def test_payment_failure_once_per_service(self):
        """Once a service has failed, a retry must succeed (no infinite loop)."""
        rng = random.Random(0)
        # Force 100% failure to make the test deterministic.
        inj = FaultInjector(rng, enabled=True, payment_rate=1.0)
        fs = FaultState()
        first = inj.roll_payment(fs, "svc_a", 100, day=0)
        assert first.status == PaymentStatus.PENDING
        # Second attempt on same service must SUCCEED (guaranteed progress).
        second = inj.roll_payment(fs, "svc_a", 100, day=1)
        assert second.status == PaymentStatus.SUCCESS

    def test_clerk_rejection_once_per_service(self):
        rng = random.Random(0)
        inj = FaultInjector(rng, enabled=True, rejection_rate=1.0)
        fs = FaultState()
        r1 = inj.roll_clerk_rejection(fs, "svc_a", day=0)
        assert r1 is not None
        # Second call same service must return None (already rejected once).
        r2 = inj.roll_clerk_rejection(fs, "svc_a", day=1)
        assert r2 is None

    def test_resolve_payment_marks_pending_as_failed(self):
        rng = random.Random(0)
        inj = FaultInjector(rng, enabled=True, payment_rate=1.0)
        fs = FaultState()
        tx = inj.roll_payment(fs, "svc_a", 500, day=0)
        assert tx.status == PaymentStatus.PENDING
        resolved = inj.resolve_payment_status(fs, tx.ref)
        assert resolved is tx
        assert resolved.status == PaymentStatus.FAILED
        assert fs.pending_tx() is None


# ──────────────────────────────────────────────────────────────────────
# INTEGRATION — each fault class end-to-end through the env
# ──────────────────────────────────────────────────────────────────────

def _find_seed_triggering(task: str, predicate, max_seeds: int = 200) -> int:
    """Sweep seeds to find one that makes ``predicate(env, obs)`` true after
    reset.  Tests use this to avoid hard-coding brittle seed magic numbers.

    ``predicate`` receives (env, obs) and returns True iff the seed is useful.
    """
    for seed in range(max_seeds):
        env = GovtServicesEnv(seed=seed, faults_enabled=True)
        obs = env.reset_for_http(task, seed=seed)
        if predicate(env, obs):
            return seed
    raise AssertionError(
        f"No seed in [0,{max_seeds}) satisfied predicate for task '{task}'"
    )


class TestPaymentFaultIntegration:
    """End-to-end payment gateway fault flow."""

    def test_payment_failure_triggers_pending_tx_and_rollback(self):
        """With payment_rate=1.0, the first pay_fee MUST return PENDING and
        leave fee_paid=False."""
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 1.0  # force for determinism
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 0.0
        # Drive to pay_fee
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        # Any mismatch issues must be resolved (for seed=0 there may be none).
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        result = env.step_for_http(_action("pay_fee", amount=1000))

        obs = result.observation
        assert len(obs.payment_transactions) == 1
        tx = obs.payment_transactions[0]
        assert tx["status"] == "pending"
        # fee_paid must have been rolled back.
        assert env._task_state.fee_paid is False
        assert "PENDING" in obs.last_action_result
        # Message must surface the transaction ref so the agent can identify
        # which tx to verify (without prescribing the Python call).
        assert tx["ref"] in obs.last_action_result

    def test_check_payment_status_resolves_then_retry_succeeds(self):
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 1.0
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 0.0
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))

        # First pay fails (forced PENDING)
        env.step_for_http(_action("pay_fee", amount=1000))
        tx_ref = env._task_state.fault_state.payments[-1].ref
        # check_payment_status → FAILED (no funds)
        status = env.step_for_http(_action(
            "check_payment_status", transaction_ref=tx_ref,
        ))
        assert status.observation.last_action_success
        assert "FAILED" in status.observation.last_action_result
        # Retry — must succeed (fault-state guarantees no second failure).
        retry = env.step_for_http(_action("pay_fee", amount=1000))
        assert retry.observation.last_action_success
        assert env._task_state.fee_paid is True

    def test_pay_fee_blocked_while_tx_pending(self):
        """Agent cannot bypass check_payment_status — a second pay_fee while a
        PENDING tx exists must fail with a helpful error."""
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 1.0
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 0.0
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        env.step_for_http(_action("pay_fee", amount=1000))          # fails (PENDING)
        # Retry without check_payment_status:
        blocked = env.step_for_http(_action("pay_fee", amount=1000))
        assert blocked.observation.last_action_success is False
        assert blocked.observation.last_action_error is not None
        assert "PENDING" in blocked.observation.last_action_error


class TestClerkRejectionIntegration:
    """End-to-end clerk rejection flow on submit_application."""

    def _drive_pan_to_submit(self, env):
        """Helper: drive PAN-Aadhaar episode up to (not including) submit.

        Caller must already have overridden ``env._fault_injector`` rates.
        """
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        env.step_for_http(_action("pay_fee", amount=1000))

    def test_clerk_rejection_surfaces_structured_reason(self):
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 1.0
        # Force CLEAR (non-ambiguous) rejection path for this test.
        env._fault_injector.ambiguous_split = 0.0
        self._drive_pan_to_submit(env)
        result = env.step_for_http(_action("submit_application"))
        obs = result.observation
        assert obs.pending_rejection is not None
        assert obs.pending_rejection["is_ambiguous"] is False
        assert obs.pending_rejection["suggested_fix_target"] is not None
        assert obs.pending_rejection["code"] in {
            "photo_unclear", "signature_mismatch", "supporting_doc_stale",
            "address_proof_insufficient", "form_data_mismatch",
        }
        # link_submitted must have been rolled back.
        assert env._task_state.link_submitted is False
        # Pending issue tag was added.
        rej_tags = [p for p in obs.pending_issues if p.startswith("clerk_rejection:")]
        assert rej_tags, f"Expected clerk_rejection tag in pending_issues, got {obs.pending_issues}"

    def test_fix_document_matching_target_clears_rejection(self):
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 1.0
        env._fault_injector.ambiguous_split = 0.0  # test clear-rejection path
        self._drive_pan_to_submit(env)
        env.step_for_http(_action("submit_application"))
        target = env._task_state.fault_state.pending_rejection.suggested_fix_target
        clear = env.step_for_http(_action("fix_document", target=target))
        obs = clear.observation
        assert obs.last_action_success is True
        assert obs.pending_rejection is None
        assert env._task_state.fault_state.pending_rejection is None
        # After the fix, resubmit must work.
        resubmit = env.step_for_http(_action("submit_application"))
        # Disable rejection rate so the resubmit doesn't also get rejected
        # (roll_clerk_rejection already marks service as rejected once).
        assert resubmit.observation.last_action_success is True
        assert env._task_state.link_submitted is True


class TestServerDowntimeIntegration:
    """End-to-end server downtime + retry flow."""

    def test_downtime_blocks_action_without_state_change(self):
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.rejection_rate = 0.0
        env._fault_injector.downtime_rate = 1.0
        # check_status is a backend-bound action present in DOWNTIMEABLE_ACTIONS.
        result = env.step_for_http(_action("check_status"))
        obs = result.observation
        assert obs.last_action_success is False
        assert "Server temporarily unavailable" in (obs.last_action_error or "")
        assert obs.server_busy_events == 1
        # Completed steps must NOT include check_status — the handler never ran.
        assert "check_status" not in env._task_state.completed_steps

    def test_downtime_retry_eventually_succeeds(self):
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.rejection_rate = 0.0
        env._fault_injector.downtime_rate = 1.0
        env.step_for_http(_action("check_status"))  # blocked by downtime
        # Lower downtime back to 0 to simulate "gateway back up".
        env._fault_injector.downtime_rate = 0.0
        env.step_for_http(_action("wait", hours=1))
        retry = env.step_for_http(_action("check_status"))
        assert retry.observation.last_action_success
        # downtime_retry_count should have credited the recovery.
        assert env._task_state.fault_state.downtime_retry_count == 1


# ──────────────────────────────────────────────────────────────────────
# GRADER — fault_resilience dimension
# ──────────────────────────────────────────────────────────────────────

class TestFaultResilienceGrader:
    """The 8th grader dimension rewards clean recovery."""

    def _run_full_pan_no_faults(self):
        env = GovtServicesEnv(seed=42, faults_enabled=False)
        env.reset_for_http("pan_aadhaar_link", seed=42)
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        if ts.already_linked_detected and not ts.already_linked_resolved:
            env.step_for_http(_action("appeal_rejection"))
        env.step_for_http(_action("pay_fee", amount=1000))
        env.step_for_http(_action("submit_application"))
        return env.step_for_http(_action("check_status"))

    def test_no_faults_scores_1(self):
        """Episodes with zero faults get 1.0 on fault_resilience."""
        result = self._run_full_pan_no_faults()
        grade = result.info["final_grade"]
        fr = next(d for d in grade["breakdown"] if d["name"] == "fault_resilience")
        assert fr["score"] == 1.0
        assert "No faults" in fr["feedback"]

    def test_unresolved_pending_tx_drags_score(self):
        """Episodes that leave a PENDING tx get partial credit at best."""
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 1.0
        env._fault_injector.rejection_rate = 0.0
        env._fault_injector.downtime_rate = 0.0
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        env.step_for_http(_action("pay_fee", amount=1000))  # stays PENDING
        # Force episode end by banging on submit (will fail due to no fee)
        # then draining steps.
        for _ in range(20):
            env.step_for_http(_action("check_status"))
            if env._done:
                break
        # Compute grade directly to avoid relying on self._done loop.
        from server.grader import grade_trajectory
        final = grade_trajectory(TaskId.PAN_AADHAAR_LINK,
                                 env._task_state, env._trajectory)
        fr = next(d for d in final.breakdown if d.name == "fault_resilience")
        assert fr.score < 1.0
        assert "unresolved PENDING" in fr.feedback or "payment recovery" in fr.feedback


# ──────────────────────────────────────────────────────────────────────
# ANTI-EXPLOIT — the fault system cannot be gamed
# ──────────────────────────────────────────────────────────────────────

class TestFaultAntiExploit:
    """Adversarial probes against the fault mechanism."""

    def test_spamming_check_payment_status_does_not_inflate_progress(self):
        """check_payment_status on a fault-free episode is informational only
        and must not advance progress."""
        env = GovtServicesEnv(seed=42, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=42)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.rejection_rate = 0.0
        env._fault_injector.downtime_rate = 0.0
        before = env._task_state.get_progress()
        for _ in range(5):
            env.step_for_http(_action("check_payment_status"))
        after = env._task_state.get_progress()
        assert after == before, "check_payment_status must not advance progress"

    def test_fix_document_random_target_does_not_clear_rejection(self):
        """Agent cannot clear a clerk rejection by guessing a different
        fix_document target."""
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 1.0
        env._fault_injector.ambiguous_split = 0.0  # test clear-rejection branch only
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        env.step_for_http(_action("pay_fee", amount=1000))
        env.step_for_http(_action("submit_application"))
        actual_target = env._task_state.fault_state.pending_rejection.suggested_fix_target
        # Pick a wrong target:
        wrong = "photo" if actual_target != "photo" else "signature"
        env.step_for_http(_action("fix_document", target=wrong))
        assert env._task_state.fault_state.pending_rejection is not None

    def test_double_pay_after_success_is_rejected(self):
        """pay_fee after a successful first pay_fee must be rejected by the
        task handler (prevents grader gaming via two SUCCESS tx)."""
        env = GovtServicesEnv(seed=42, faults_enabled=False)
        env.reset_for_http("pan_aadhaar_link", seed=42)
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        env.step_for_http(_action("pay_fee", amount=1000))
        second = env.step_for_http(_action("pay_fee", amount=1000))
        assert second.observation.last_action_success is False

    def test_downtime_does_not_count_as_completed_step(self):
        """A server-busy rejection must not credit the agent with progress or
        completed_steps."""
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.rejection_rate = 0.0
        env._fault_injector.downtime_rate = 1.0
        before_completed = list(env._task_state.completed_steps)
        env.step_for_http(_action("check_status"))
        after_completed = list(env._task_state.completed_steps)
        assert before_completed == after_completed
        assert "check_status" not in after_completed

    def test_clerk_rejection_does_not_persist_across_services(self):
        """A rejection on service A must only surface a pending_rejection for A,
        never spontaneously clear when the agent works on a different service."""
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 1.0
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        env.step_for_http(_action("pay_fee", amount=1000))
        env.step_for_http(_action("submit_application"))
        assert env._task_state.fault_state.pending_rejection is not None
        # Unrelated status polls must not clear it.
        for _ in range(3):
            env.step_for_http(_action("check_status"))
        assert env._task_state.fault_state.pending_rejection is not None

    def test_resubmit_while_rejection_pending_is_rolled_back(self):
        """Agent cannot bypass a rejection by re-submitting without fixing.

        The action still executes (no hard block, no invalid_action penalty),
        but the counter clerk returns it unprocessed — submission state is
        rolled back, rejection stays pending, no progress credited. This
        enforces investigation without prescribing it.
        """
        env = GovtServicesEnv(seed=0, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=0)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 1.0
        env._fault_injector.ambiguous_split = 1.0  # force ambiguous path
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        env.step_for_http(_action("pay_fee", amount=1000))
        env.step_for_http(_action("submit_application"))  # → ambiguous rejection

        pending_before = env._task_state.fault_state.pending_rejection
        assert pending_before is not None
        progress_before = env._task_state.get_progress()
        submitted_before = getattr(env._task_state, "link_submitted", False)

        # Agent tries the lazy bypass: re-submit without fixing anything.
        result = env.step_for_http(_action("submit_application"))

        # Rejection is STILL pending (not cleared by a bare re-submit).
        assert env._task_state.fault_state.pending_rejection is not None, (
            "Rejection must stay pending after a bare re-submit"
        )
        # Task-level submission flag was rolled back (no progress credit).
        submitted_after = getattr(env._task_state, "link_submitted", False)
        assert submitted_after == submitted_before, (
            "Re-submit must not advance the task's submission state "
            "while a rejection is pending"
        )
        # Progress did NOT go up.
        progress_after = env._task_state.get_progress()
        assert progress_after <= progress_before, (
            f"Progress must not advance on a bare re-submit "
            f"(before={progress_before}, after={progress_after})"
        )
        # Observation reflects the factual outcome.
        obs = result.observation
        assert obs.last_action_success is False
        assert "unresolved" in (obs.last_action_result or "").lower()
        # And no invalid_action_count bump (this is a signal, not a block).
        assert getattr(env._task_state, "invalid_action_count", 0) == 0, (
            "Re-submit during pending rejection must not count as invalid"
        )


# ──────────────────────────────────────────────────────────────────────
# AMBIGUOUS REJECTION — no-hint clerk rejection
# ──────────────────────────────────────────────────────────────────────

class TestAmbiguousRejection:
    """Ambiguous clerk rejections hide the fix target from the agent."""

    def _drive_pan_to_submit(self, env):
        env.step_for_http(_action("check_prerequisites"))
        env.step_for_http(_action("compare_documents"))
        ts = env._task_state
        if ts.name_mismatch_detected and not ts.name_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_name"))
        if ts.dob_mismatch_detected and not ts.dob_fixed:
            env.step_for_http(_action("fix_document", target="aadhaar_dob"))
        env.step_for_http(_action("pay_fee", amount=1000))

    def _force_ambiguous_env(self, seed=0):
        env = GovtServicesEnv(seed=seed, faults_enabled=True)
        env.reset_for_http("pan_aadhaar_link", seed=seed)
        env._fault_injector.payment_rate = 0.0
        env._fault_injector.downtime_rate = 0.0
        env._fault_injector.rejection_rate = 1.0
        env._fault_injector.ambiguous_split = 1.0  # every rejection is ambiguous
        return env

    def test_ambiguous_rejection_hides_fix_target_from_observation(self):
        """The observation's pending_rejection must NOT leak suggested_fix_target
        when the rejection is ambiguous."""
        env = self._force_ambiguous_env()
        self._drive_pan_to_submit(env)
        result = env.step_for_http(_action("submit_application"))
        obs = result.observation
        assert obs.pending_rejection is not None
        assert obs.pending_rejection["is_ambiguous"] is True
        # The hidden ground truth must NOT be in the observation.
        assert obs.pending_rejection["suggested_fix_target"] is None
        # Internal state still carries the truth so the env can validate fixes.
        assert env._task_state.fault_state.pending_rejection.suggested_fix_target in {
            "photo", "signature", "supporting_document",
            "address_proof", "form_data",
        }

    def test_ambiguous_rejection_fault_event_logged(self):
        """The fault_events list records ambiguous_rejection specifically."""
        env = self._force_ambiguous_env()
        self._drive_pan_to_submit(env)
        env.step_for_http(_action("submit_application"))
        events = env._task_state.fault_state.fault_events
        types = [e["type"] for e in events]
        assert "ambiguous_rejection" in types
        assert "clerk_rejection" not in types  # split forces ambiguous path

    def test_correct_fix_clears_ambiguous_rejection(self):
        """Once the agent guesses the ground truth, the rejection clears and
        resubmit works."""
        env = self._force_ambiguous_env()
        self._drive_pan_to_submit(env)
        env.step_for_http(_action("submit_application"))
        truth = env._task_state.fault_state.pending_rejection.suggested_fix_target
        result = env.step_for_http(_action("fix_document", target=truth))
        assert result.observation.last_action_success is True
        assert env._task_state.fault_state.pending_rejection is None
        # Resolved counter bumped.
        assert env._task_state.fault_state.ambiguous_rejections_resolved == 1
        # Zero wrong guesses on first-try success.
        assert env._task_state.fault_state.ambiguous_wrong_guesses == 0

    def test_wrong_fix_increments_wrong_guesses_and_keeps_rejection(self):
        """A wrong fix_document target on an ambiguous rejection:
           - does NOT clear the rejection
           - DOES bump ambiguous_wrong_guesses by 1
           - returns a vague 'still rejected' error
        """
        env = self._force_ambiguous_env()
        self._drive_pan_to_submit(env)
        env.step_for_http(_action("submit_application"))
        truth = env._task_state.fault_state.pending_rejection.suggested_fix_target
        wrong = "photo" if truth != "photo" else "signature"
        result = env.step_for_http(_action("fix_document", target=wrong))
        assert result.observation.last_action_success is False
        assert env._task_state.fault_state.pending_rejection is not None
        assert env._task_state.fault_state.ambiguous_wrong_guesses == 1
        # Error message must NOT prescribe specific actions or parameters.
        err = result.observation.last_action_error or ""
        assert "fix_document(" not in err
        assert "target=" not in err

    def test_deduction_efficiency_tracked_across_multiple_guesses(self):
        """Multiple wrong guesses accumulate; final correct guess still clears
        the rejection."""
        env = self._force_ambiguous_env()
        self._drive_pan_to_submit(env)
        env.step_for_http(_action("submit_application"))
        truth = env._task_state.fault_state.pending_rejection.suggested_fix_target
        wrongs = [t for t in
                  ["photo", "signature", "supporting_document",
                   "address_proof", "form_data"]
                  if t != truth][:3]
        for w in wrongs:
            env.step_for_http(_action("fix_document", target=w))
        assert env._task_state.fault_state.ambiguous_wrong_guesses == 3
        assert env._task_state.fault_state.pending_rejection is not None
        # Finally guess right:
        env.step_for_http(_action("fix_document", target=truth))
        assert env._task_state.fault_state.pending_rejection is None
        assert env._task_state.fault_state.ambiguous_wrong_guesses == 3
        assert env._task_state.fault_state.ambiguous_rejections_resolved == 1

    def test_ambiguous_grader_rewards_efficient_deduction(self):
        """Agent A clears on first guess: full ambiguous_recovery credit.
        Agent B needs 4 wrong guesses first: half credit.
        A must score strictly higher than B on fault_resilience."""
        from server.grader import grade_trajectory
        from server.models import TaskId

        def run(wrong_guesses_before_correct: int):
            env = self._force_ambiguous_env()
            self._drive_pan_to_submit(env)
            env.step_for_http(_action("submit_application"))
            truth = env._task_state.fault_state.pending_rejection.suggested_fix_target
            wrongs = [t for t in
                      ["photo", "signature", "supporting_document",
                       "address_proof", "form_data"]
                      if t != truth][:wrong_guesses_before_correct]
            for w in wrongs:
                env.step_for_http(_action("fix_document", target=w))
            env.step_for_http(_action("fix_document", target=truth))
            env.step_for_http(_action("submit_application"))
            grade = grade_trajectory(
                TaskId.PAN_AADHAAR_LINK, env._task_state, env._trajectory,
            )
            return next(
                d for d in grade.breakdown if d.name == "fault_resilience"
            )

        a = run(0)
        b = run(4)
        assert a.score > b.score, (
            f"Efficient deducer ({a.score}) must outscore brute-forcer "
            f"({b.score}). Feedback A: {a.feedback} | B: {b.feedback}"
        )
