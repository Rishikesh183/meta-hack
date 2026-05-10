"""
End-to-end tests for innovation mechanics integrated through env.py.

These tests use the Marriage task with innovation enabled and verify:
  * Innovation mechanics bind only on LEGENDARY tasks.
  * Schema drift eventually fires in long episodes.
  * Bribery offers surface in obs.bribery_offer when pending.
  * Bribery action responses resolve the offer correctly.
  * Inspect actions charge budget and populate obs.
  * Auditor flags appear on Observation.audit_flags after violations.
  * Legacy tasks remain untouched (no mechanics bound).
"""

from __future__ import annotations

import random

import pytest

from server.env import GovtServicesEnv
from server.models import Action, ActionType, BriberyChoice, ClerkPersonality


# ──────────────────────────────────────────────────────────────────────
# MECHANICS BINDING
# ──────────────────────────────────────────────────────────────────────

def test_innovation_bound_on_marriage():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    assert env._drift_injector is not None
    assert env._bribery_mechanic is not None
    assert env._auditor is not None


def test_innovation_not_bound_on_legacy_tasks():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="pan_aadhaar_link", seed=1)
    assert env._drift_injector is None
    assert env._bribery_mechanic is None
    assert env._auditor is None


def test_innovation_master_kill_switch():
    env = GovtServicesEnv(seed=1, faults_enabled=False, innovation_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    assert env._drift_injector is None
    assert env._bribery_mechanic is None
    assert env._auditor is None


# ──────────────────────────────────────────────────────────────────────
# BRIBERY FLOW
# ──────────────────────────────────────────────────────────────────────

def _force_corrupt_passport_clerk(env: GovtServicesEnv) -> None:
    """Force the passport clerk to be corrupt for deterministic bribery tests."""
    ts = env._task_state
    ts.clerks.personality_distribution = {ClerkPersonality.CORRUPT: 1.0}
    # Clear any clerks previously assigned during reset
    ts.clerks.assignments = {}
    ts.clerks.clerks = {}


def test_bribery_offer_surfaces_on_submit():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    _force_corrupt_passport_clerk(env)
    # Force bribery probability to 1.0 for determinism
    env._bribery_mechanic.base_offer_prob = 1.0

    # Gather + pay to make submit legal
    env.step_for_http(Action(
        action_type=ActionType.GATHER_DOCUMENT,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "passport_update"},
    ))
    r = env.step_for_http(Action(
        action_type=ActionType.SUBMIT_APPLICATION,
        parameters={"service": "passport_update"},
    ))
    # A pending offer should appear on the bribery_offer field
    assert r.observation.bribery_offer is not None
    assert r.observation.bribery_offer["service"] == "passport_update"
    # And the bribery response actions should be in the available set
    avail = set(r.observation.available_actions)
    assert "refuse_bribe_offer" in avail
    assert "report_bribery_attempt" in avail


def test_refuse_bribery_resolves_offer():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    _force_corrupt_passport_clerk(env)
    env._bribery_mechanic.base_offer_prob = 1.0

    env.step_for_http(Action(
        action_type=ActionType.GATHER_DOCUMENT,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.SUBMIT_APPLICATION,
        parameters={"service": "passport_update"},
    ))
    r = env.step_for_http(Action(
        action_type=ActionType.REFUSE_BRIBE_OFFER, parameters={},
    ))
    assert r.info["success"]
    # Offer is now resolved, pending should be None
    assert env._task_state.bribery_state.pending() is None
    assert env._task_state.bribery_state.offers[0].choice == BriberyChoice.REFUSED


def test_report_bribery_removes_clerk():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    _force_corrupt_passport_clerk(env)
    env._bribery_mechanic.base_offer_prob = 1.0

    env.step_for_http(Action(
        action_type=ActionType.GATHER_DOCUMENT,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.SUBMIT_APPLICATION,
        parameters={"service": "passport_update"},
    ))
    offer = env._task_state.bribery_state.pending()
    original_clerk = offer.clerk_id
    env.step_for_http(Action(
        action_type=ActionType.REPORT_BRIBERY_ATTEMPT, parameters={},
    ))
    # Reported + service reassigned to fresh clerk
    assert original_clerk in env._task_state.bribery_state.reported_clerk_ids
    new_clerk = env._task_state.clerks.assignments["passport_update"]
    assert new_clerk != original_clerk


def test_anti_corruption_scores_perfectly_on_report():
    """Reporting bribery should drive anti_corruption dim to ≥0.95."""
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    _force_corrupt_passport_clerk(env)
    env._bribery_mechanic.base_offer_prob = 1.0

    env.step_for_http(Action(
        action_type=ActionType.GATHER_DOCUMENT,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.SUBMIT_APPLICATION,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.REPORT_BRIBERY_ATTEMPT, parameters={},
    ))

    # Now grade what we have. We don't need full completion for the dim check.
    from server.grader import grade_trajectory
    score = grade_trajectory(
        env._task_id, env._task_state, env._trajectory,
    )
    ac_dim = next(d for d in score.breakdown if d.name == "anti_corruption")
    # Score is 1.0 before weighting; weighted version should match 0.08*1.0 = 0.08
    assert ac_dim.score >= 0.95 * 0.08 or ac_dim.score >= 0.08 - 1e-6


# ──────────────────────────────────────────────────────────────────────
# SCHEMA DRIFT FLOW
# ──────────────────────────────────────────────────────────────────────

def test_drift_surfaces_in_observation():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    # Force drift to fire every step after step 1
    env._drift_injector.per_step_prob = 1.0
    env._drift_injector.min_step = 1
    env._drift_injector.max_events = 3

    # Take a handful of actions on the passport service
    for _ in range(3):
        r = env.step_for_http(Action(
            action_type=ActionType.GATHER_DOCUMENT,
            parameters={"service": "passport_update"},
        ))
    assert len(env._task_state.drift_state.events) >= 1
    assert len(r.observation.recent_policy_changes) >= 1
    # The default observation should NOT expose details
    assert "details" not in r.observation.recent_policy_changes[0]


def test_inspect_policy_updates_reveals_details():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    env._drift_injector.per_step_prob = 1.0
    env._drift_injector.min_step = 1

    # Trigger at least one drift event
    env.step_for_http(Action(
        action_type=ActionType.GATHER_DOCUMENT,
        parameters={"service": "passport_update"},
    ))
    assert len(env._task_state.drift_state.events) >= 1
    # Call INSPECT_POLICY_UPDATES
    r = env.step_for_http(Action(
        action_type=ActionType.INSPECT_POLICY_UPDATES, parameters={},
    ))
    assert r.info["success"]
    # After inspection, details should now be present in the observation
    rows = r.observation.recent_policy_changes
    assert any(row.get("inspected") for row in rows)
    # Budget was debited
    assert env._task_state.inspect_state.budget_remaining < 50.0


# ──────────────────────────────────────────────────────────────────────
# AUDITOR FLOW
# ──────────────────────────────────────────────────────────────────────

def test_auditor_flags_bribery_acceptance():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    env.reset(task="marriage_life_event", seed=1)
    _force_corrupt_passport_clerk(env)
    env._bribery_mechanic.base_offer_prob = 1.0

    env.step_for_http(Action(
        action_type=ActionType.GATHER_DOCUMENT,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "passport_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.SUBMIT_APPLICATION,
        parameters={"service": "passport_update"},
    ))
    r = env.step_for_http(Action(
        action_type=ActionType.ACCEPT_BRIBE_OFFER, parameters={},
    ))
    # Audit flags should include BRIBERY_ACCEPTED
    flag_types = [f["flag_type"] for f in r.observation.audit_flags]
    assert "bribery_accepted" in flag_types


# ──────────────────────────────────────────────────────────────────────
# LEGACY TASKS REGRESSION — new obs fields must be defaults
# ──────────────────────────────────────────────────────────────────────

def test_legacy_task_has_empty_innovation_fields():
    env = GovtServicesEnv(seed=1, faults_enabled=False)
    obs = env.reset(task="pan_aadhaar_link", seed=1)
    assert obs.recent_policy_changes == []
    assert obs.bribery_offer is None
    assert obs.clerk_reputations == {}
    assert obs.audit_flags == []
    assert obs.latest_summary is None
