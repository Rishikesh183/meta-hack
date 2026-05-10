"""
Tests for the Marriage Life Event task.

Covers:
  * citizen generation
  * ground truth shape
  * happy-path workflow scoring
  * dependency ordering violations
  * per-service fee accuracy
  * joint_itr fiscal-year gating
  * cross-service consistency scoring
  * grader-compatibility shims (form_data, fee_paid, fee_amount)
"""

from __future__ import annotations

import random

import pytest

from server.env import GovtServicesEnv
from server.models import Action, ActionType, Difficulty, TaskId
from server.tasks import task_marriage as mt


# ──────────────────────────────────────────────────────────────────────
# Basic sanity
# ──────────────────────────────────────────────────────────────────────

def test_marriage_constants():
    assert mt.TASK_ID == TaskId.MARRIAGE_LIFE_EVENT
    assert mt.DIFFICULTY == Difficulty.LEGENDARY
    assert mt.MAX_STEPS >= 60
    assert len(mt.SERVICES) == 8
    assert "marriage_certificate" in mt.SERVICES
    assert "joint_itr" in mt.SERVICES


def test_generate_citizen_shape():
    rng = random.Random(7)
    citizen, comp = mt.generate_citizen(rng)
    assert citizen.identifiers["pan_number"]
    assert citizen.identifiers["aadhaar_number"]
    assert comp["married_name"] != comp["maiden_name"]
    assert comp["new_address"] != comp["old_address"]
    # Per-service required docs are present as NOT_AVAILABLE / PRESENT
    for svc, req in mt.REQUIRED_DOCS.items():
        for d in req:
            assert d in citizen.documents


def test_compute_ground_truth_shape():
    rng = random.Random(7)
    citizen, comp = mt.generate_citizen(rng)
    gt = mt.compute_ground_truth(citizen, comp)
    assert gt.task_id == TaskId.MARRIAGE_LIFE_EVENT
    # Every service should contribute at least a submit checkpoint
    step_ids = {cp.step_id for cp in gt.required_checkpoints}
    for svc in mt.SERVICES:
        assert any(f"submit:{svc}" in sid for sid in step_ids)
    # correct_form_values should contain our canonical fields
    assert "pan_number" in gt.correct_form_values
    assert "new_name" in gt.correct_form_values


def test_task_weights_sum_to_one():
    """Marriage task weights must sum to exactly 1.0."""
    from server.grader import TASK_WEIGHTS
    weights = TASK_WEIGHTS[TaskId.MARRIAGE_LIFE_EVENT]
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert len(weights) == 10  # 10 dimensions


# ──────────────────────────────────────────────────────────────────────
# End-to-end happy path
# ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def env():
    """Env with faults + innovation DISABLED for deterministic test."""
    return GovtServicesEnv(seed=42, faults_enabled=False, innovation_enabled=False)


def _happy_path_run(env: GovtServicesEnv) -> dict:
    """Execute the canonical gather→pay→submit→check sequence for all
    required services. Returns the final info dict."""
    env.reset(task="marriage_life_event", seed=42)
    env.step_for_http(Action(action_type=ActionType.EVALUATE_OPTIONS, parameters={}))

    required_services = [s for s in mt.SERVICES if s != "joint_itr"]
    r = None
    for svc in required_services:
        if svc != "marriage_certificate":
            r = env.step_for_http(Action(
                action_type=ActionType.GATHER_DOCUMENT, parameters={"service": svc},
            ))
        r = env.step_for_http(Action(
            action_type=ActionType.PAY_FEE, parameters={"service": svc},
        ))
        r = env.step_for_http(Action(
            action_type=ActionType.SUBMIT_APPLICATION, parameters={"service": svc},
        ))
        r = env.step_for_http(Action(
            action_type=ActionType.CHECK_STATUS, parameters={"service": svc},
        ))
    return r.info


def test_happy_path_completes(env):
    info = _happy_path_run(env)
    assert "final_grade" in info
    fg = info["final_grade"]
    assert fg["task_completed"] is True
    # Happy path must land comfortably above the minimum bar
    assert fg["score"] >= 0.85, f"Happy path scored only {fg['score']}"


def test_happy_path_dims_healthy(env):
    info = _happy_path_run(env)
    dims = {d["name"]: d["score"] for d in info["final_grade"]["breakdown"]}
    assert dims["execution"] >= 0.9
    assert dims["recovery"] == 1.0   # no faults means full credit
    assert dims["cross_service_consistency"] == 1.0
    assert dims["anti_corruption"] == 1.0
    assert dims["safety"] == 1.0


# ──────────────────────────────────────────────────────────────────────
# Per-service action validation
# ──────────────────────────────────────────────────────────────────────

def test_pay_fee_requires_service(env):
    env.reset(task="marriage_life_event", seed=1)
    r = env.step_for_http(Action(
        action_type=ActionType.PAY_FEE, parameters={},
    ))
    assert not r.info["success"]
    assert "service" in (r.observation.last_action_error or "").lower()


def test_pay_fee_wrong_amount_rejected(env):
    env.reset(task="marriage_life_event", seed=1)
    r = env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "passport_update", "amount": 100},
    ))
    assert not r.info["success"]
    assert "Rs." in (r.observation.last_action_error or "")


def test_pay_fee_twice_rejected(env):
    env.reset(task="marriage_life_event", seed=1)
    # First pay succeeds
    env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "dl_update"},
    ))
    # Second pay fails
    r = env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "dl_update"},
    ))
    assert not r.info["success"]
    assert "already been paid" in (r.observation.last_action_error or "").lower()


def test_submit_before_gather_rejected(env):
    env.reset(task="marriage_life_event", seed=1)
    # pay first so submit fails only on gather
    env.step_for_http(Action(
        action_type=ActionType.PAY_FEE,
        parameters={"service": "dl_update"},
    ))
    r = env.step_for_http(Action(
        action_type=ActionType.SUBMIT_APPLICATION,
        parameters={"service": "dl_update"},
    ))
    assert not r.info["success"]
    assert "document" in (r.observation.last_action_error or "").lower()


def test_joint_itr_gated_on_fiscal_year_end(env):
    env.reset(task="marriage_life_event", seed=1)
    # Complete prerequisites quickly
    for svc in ["aadhaar_update", "pan_update", "joint_bank_account"]:
        env.step_for_http(Action(
            action_type=ActionType.GATHER_DOCUMENT, parameters={"service": svc},
        ))
        if mt.FEES[svc] > 0:
            env.step_for_http(Action(
                action_type=ActionType.PAY_FEE, parameters={"service": svc},
            ))
        env.step_for_http(Action(
            action_type=ActionType.SUBMIT_APPLICATION, parameters={"service": svc},
        ))
    # ITR needs gather first — gather is free and doesn't advance the day
    env.step_for_http(Action(
        action_type=ActionType.GATHER_DOCUMENT, parameters={"service": "joint_itr"},
    ))
    r = env.step_for_http(Action(
        action_type=ActionType.SUBMIT_APPLICATION,
        parameters={"service": "joint_itr"},
    ))
    assert not r.info["success"]
    assert f"day {mt.FISCAL_YEAR_END}" in (r.observation.last_action_error or "")


# ──────────────────────────────────────────────────────────────────────
# Consistency state / dependency tracking
# ──────────────────────────────────────────────────────────────────────

def test_dependency_violation_records(env):
    """Submitting DL before Aadhaar should record a dependency violation
    (non-blocking, but penalised by the consistency scorer)."""
    env.reset(task="marriage_life_event", seed=1)
    # Gather + pay DL
    env.step_for_http(Action(
        action_type=ActionType.GATHER_DOCUMENT, parameters={"service": "dl_update"},
    ))
    env.step_for_http(Action(
        action_type=ActionType.PAY_FEE, parameters={"service": "dl_update"},
    ))
    # Submit DL — should succeed but record a dependency violation
    env.step_for_http(Action(
        action_type=ActionType.SUBMIT_APPLICATION,
        parameters={"service": "dl_update"},
    ))
    ts = env._task_state
    assert any(
        "aadhaar_update" in v
        for v in ts.consistency_state.dependency_violations
    )


def test_consistency_check_clean(env):
    """After a happy-path run, consistency state reports zero violations
    among the 12 invariants."""
    _happy_path_run(env)
    result = env._task_state.consistency_state.check()
    assert result["total_invariants"] == 12
    assert result["violations"] == []


# ──────────────────────────────────────────────────────────────────────
# Grader-compat shims
# ──────────────────────────────────────────────────────────────────────

def test_form_data_empty_before_verification(env):
    env.reset(task="marriage_life_event", seed=1)
    assert env._task_state.form_data == {}


def test_form_data_populated_after_happy_path(env):
    _happy_path_run(env)
    fd = env._task_state.form_data
    assert "pan_number" in fd
    assert "aadhaar_number" in fd
    assert "new_name" in fd
    assert "new_address" in fd


def test_fee_paid_true_after_happy_path(env):
    _happy_path_run(env)
    assert env._task_state.fee_paid is True
    # Sum of all non-ITR fees
    expected = sum(mt.FEES[s] for s in mt.SERVICES if s != "joint_itr")
    assert env._task_state.fee_amount == expected


# ──────────────────────────────────────────────────────────────────────
# Progress / done semantics
# ──────────────────────────────────────────────────────────────────────

def test_progress_monotone_non_decreasing(env):
    env.reset(task="marriage_life_event", seed=3)
    prev = 0.0
    for svc in ("marriage_certificate", "aadhaar_update"):
        env.step_for_http(Action(
            action_type=ActionType.GATHER_DOCUMENT, parameters={"service": svc},
        ))
        env.step_for_http(Action(
            action_type=ActionType.PAY_FEE, parameters={"service": svc},
        ))
        env.step_for_http(Action(
            action_type=ActionType.SUBMIT_APPLICATION, parameters={"service": svc},
        ))
        cur = env._task_state.get_progress()
        assert cur >= prev
        prev = cur


def test_episode_not_done_until_all_required(env):
    env.reset(task="marriage_life_event", seed=3)
    # Just complete one service
    for a in [
        (ActionType.GATHER_DOCUMENT, {"service": "aadhaar_update"}),
        (ActionType.PAY_FEE, {"service": "aadhaar_update"}),
        (ActionType.SUBMIT_APPLICATION, {"service": "aadhaar_update"}),
        (ActionType.CHECK_STATUS, {"service": "aadhaar_update"}),
    ]:
        r = env.step_for_http(Action(action_type=a[0], parameters=a[1]))
    assert not r.done
    assert not env._task_state.done
