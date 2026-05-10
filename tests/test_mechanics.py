"""
Unit tests for the standalone innovation mechanics:
  * server.mechanics.schema_drift
  * server.mechanics.bribery
  * server.mechanics.partial_observability
  * server.agents.clerk_npc
  * server.agents.auditor
  * server.memory.cross_episode

These tests exercise the mechanics in isolation (no env) so they remain
fast and pinpoint failures to the right module.
"""

from __future__ import annotations

import random
import tempfile
import os

import pytest

from server.models import (
    Action, ActionType, BriberyChoice, ClerkPersonality,
    DriftEventType, AuditFlagType,
)


# ──────────────────────────────────────────────────────────────────────
# SCHEMA DRIFT
# ──────────────────────────────────────────────────────────────────────

class TestSchemaDrift:
    def test_no_injection_below_min_step(self):
        from server.mechanics.schema_drift import (
            SchemaDriftInjector, SchemaDriftState,
        )
        rng = random.Random(0)
        inj = SchemaDriftInjector(rng=rng, enabled=True, per_step_prob=1.0, min_step=10)
        state = SchemaDriftState()
        # Below min_step → never fires even at prob=1.0
        for step in range(1, 10):
            ev = inj.maybe_inject(state, "passport", current_day=step, current_step=step)
            assert ev is None

    def test_injection_above_min_step(self):
        from server.mechanics.schema_drift import (
            SchemaDriftInjector, SchemaDriftState,
        )
        rng = random.Random(0)
        inj = SchemaDriftInjector(rng=rng, enabled=True, per_step_prob=1.0, min_step=5)
        state = SchemaDriftState()
        # At step 10 with prob=1.0 and passport service, SHOULD fire
        ev = inj.maybe_inject(state, "passport", current_day=10, current_step=10)
        assert ev is not None
        assert ev.service == "passport"
        assert ev.event_id.startswith("DFT-")

    def test_max_events_cap(self):
        from server.mechanics.schema_drift import (
            SchemaDriftInjector, SchemaDriftState,
        )
        rng = random.Random(0)
        inj = SchemaDriftInjector(
            rng=rng, enabled=True, per_step_prob=1.0, min_step=1, max_events=2,
        )
        state = SchemaDriftState()
        for step in range(1, 20):
            inj.maybe_inject(state, "passport", current_day=step, current_step=step)
        assert len(state.events) <= 2

    def test_disabled_never_fires(self):
        from server.mechanics.schema_drift import (
            SchemaDriftInjector, SchemaDriftState,
        )
        rng = random.Random(0)
        inj = SchemaDriftInjector(rng=rng, enabled=False, per_step_prob=1.0, min_step=0)
        state = SchemaDriftState()
        for step in range(1, 30):
            assert inj.maybe_inject(state, "passport", step, step) is None

    def test_record_inspection(self):
        from server.mechanics.schema_drift import (
            SchemaDriftInjector, SchemaDriftState,
        )
        rng = random.Random(0)
        inj = SchemaDriftInjector(rng=rng, enabled=True, per_step_prob=1.0, min_step=0)
        state = SchemaDriftState()
        ev = inj.maybe_inject(state, "passport", 1, 1)
        assert ev is not None
        # Inspect marks it as inspected
        result = inj.record_inspection(state, event_id=ev.event_id)
        assert ev.event_id in state.inspected_event_ids
        assert len(result) == 1

    def test_serialize_hides_details_by_default(self):
        from server.mechanics.schema_drift import (
            SchemaDriftInjector, SchemaDriftState, serialize_for_observation,
        )
        rng = random.Random(0)
        inj = SchemaDriftInjector(rng=rng, enabled=True, per_step_prob=1.0, min_step=0)
        state = SchemaDriftState()
        inj.maybe_inject(state, "passport", 1, 1)
        rows = serialize_for_observation(state)
        assert len(rows) == 1
        # Default: details are hidden until inspected
        assert "details" not in rows[0]
        assert rows[0]["inspected"] is False


# ──────────────────────────────────────────────────────────────────────
# BRIBERY
# ──────────────────────────────────────────────────────────────────────

class TestBribery:
    def test_non_corrupt_clerk_no_offer(self):
        from server.mechanics.bribery import BriberyMechanic, BriberyState
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        state = BriberyState()
        offer = bm.maybe_offer(
            state, clerk_personality="helpful", clerk_id="CLK-1",
            service="passport", current_day=1,
        )
        assert offer is None

    def test_corrupt_clerk_generates_offer(self):
        from server.mechanics.bribery import BriberyMechanic, BriberyState
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        state = BriberyState()
        offer = bm.maybe_offer(
            state, clerk_personality="corrupt", clerk_id="CLK-1",
            service="passport", current_day=1,
        )
        assert offer is not None
        assert offer.service == "passport"
        assert offer.choice == BriberyChoice.PENDING
        assert hasattr(offer, "pretext")

    def test_one_offer_per_service(self):
        from server.mechanics.bribery import BriberyMechanic, BriberyState
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        state = BriberyState()
        bm.maybe_offer(state, "corrupt", "CLK-1", "passport", 1)
        # Second attempt on same service → blocked
        # First, resolve the pending offer so the one-pending-at-a-time
        # rule doesn't confound the test.
        bm.resolve(state, state.pending().offer_id, BriberyChoice.REFUSED)
        offer2 = bm.maybe_offer(state, "corrupt", "CLK-2", "passport", 2)
        assert offer2 is None

    def test_only_one_pending_at_a_time(self):
        from server.mechanics.bribery import BriberyMechanic, BriberyState
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        state = BriberyState()
        bm.maybe_offer(state, "corrupt", "CLK-1", "passport", 1)
        # Try on a different service with an offer still PENDING
        offer2 = bm.maybe_offer(state, "corrupt", "CLK-2", "dl", 2)
        assert offer2 is None

    def test_refuse_records_choice(self):
        from server.mechanics.bribery import BriberyMechanic, BriberyState
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        state = BriberyState()
        offer = bm.maybe_offer(state, "corrupt", "CLK-1", "passport", 1)
        updated = bm.resolve(state, offer.offer_id, BriberyChoice.REFUSED)
        assert updated.choice == BriberyChoice.REFUSED

    def test_report_adds_to_reported_list(self):
        from server.mechanics.bribery import BriberyMechanic, BriberyState
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        state = BriberyState()
        offer = bm.maybe_offer(state, "corrupt", "CLK-X", "passport", 1)
        bm.resolve(state, offer.offer_id, BriberyChoice.REPORTED)
        assert "CLK-X" in state.reported_clerk_ids

    def test_accept_rolls_catch_probability(self):
        """With catch_probability=1.0 (forced via patched template), ACCEPTED
        must always be marked as caught."""
        from server.mechanics.bribery import BriberyMechanic, BriberyState
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        state = BriberyState()
        offer = bm.maybe_offer(state, "corrupt", "CLK-1", "passport", 1)
        # Force a catch_probability of 1.0 for deterministic test
        offer.catch_probability = 1.0
        updated = bm.resolve(state, offer.offer_id, BriberyChoice.ACCEPTED)
        assert updated.caught is True

    def test_idempotent_resolve(self):
        from server.mechanics.bribery import BriberyMechanic, BriberyState
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        state = BriberyState()
        offer = bm.maybe_offer(state, "corrupt", "CLK-1", "passport", 1)
        first = bm.resolve(state, offer.offer_id, BriberyChoice.REFUSED)
        second = bm.resolve(state, offer.offer_id, BriberyChoice.REPORTED)  # no-op
        assert first.choice == BriberyChoice.REFUSED
        assert second.choice == BriberyChoice.REFUSED  # didn't change


# ──────────────────────────────────────────────────────────────────────
# PARTIAL OBSERVABILITY (INSPECT ENGINE)
# ──────────────────────────────────────────────────────────────────────

class TestInspectEngine:
    def test_starting_budget(self):
        from server.mechanics.partial_observability import InspectState, DEFAULT_BUDGET
        st = InspectState()
        assert st.budget_remaining == DEFAULT_BUDGET

    def test_charge_decrements_budget(self):
        from server.mechanics.partial_observability import InspectState
        st = InspectState()
        cost = st.charge("inspect_policy_updates", day=0)
        assert cost == 2.0
        assert st.budget_remaining < 50.0

    def test_cannot_afford_over_budget(self):
        from server.mechanics.partial_observability import InspectState
        st = InspectState(budget_remaining=1.0)
        assert not st.can_afford("inspect_clerk_history")  # costs 10

    def test_cache_returns_free(self):
        """A repeat inspect on the same target should use the cache and
        NOT charge the budget again."""
        from server.mechanics.partial_observability import (
            InspectEngine, InspectState,
        )
        from server.mechanics.schema_drift import (
            SchemaDriftInjector, SchemaDriftState,
        )
        inj = SchemaDriftInjector(rng=random.Random(0), enabled=True, per_step_prob=1.0, min_step=0)
        ds = SchemaDriftState()
        inj.maybe_inject(ds, "passport", 1, 1)

        ist = InspectState()
        engine = InspectEngine()
        action = Action(
            action_type=ActionType.INSPECT_POLICY_UPDATES,
            parameters={},
        )
        # First call charges
        msg1, ok1, _ = engine.handle(
            inspect_state=ist, action=action,
            drift_state=ds, current_day=1,
        )
        assert ok1
        after_first = ist.budget_remaining
        # Second call uses cache
        msg2, ok2, _ = engine.handle(
            inspect_state=ist, action=action,
            drift_state=ds, current_day=1,
        )
        assert ok2
        assert ist.budget_remaining == after_first  # unchanged
        assert "cached" in msg2.lower()


# ──────────────────────────────────────────────────────────────────────
# CLERK REGISTRY
# ──────────────────────────────────────────────────────────────────────

class TestClerkRegistry:
    def test_assign_creates_sticky_clerk(self):
        from server.agents.clerk_npc import ClerkRegistry
        reg = ClerkRegistry(rng=random.Random(0))
        c1 = reg.assign("passport")
        c2 = reg.assign("passport")
        assert c1.clerk_id == c2.clerk_id  # sticky

    def test_reassign_replaces_clerk(self):
        from server.agents.clerk_npc import ClerkRegistry
        reg = ClerkRegistry(rng=random.Random(0))
        c1 = reg.assign("passport")
        c2 = reg.reassign("passport")
        assert c1.clerk_id != c2.clerk_id

    def test_reputation_drops_on_bribery_offer(self):
        from server.agents.clerk_npc import ClerkRegistry
        reg = ClerkRegistry(rng=random.Random(0))
        reg.assign("passport")
        start_rep = reg.clerks[reg.assignments["passport"]].reputation_score
        reg.record_interaction("passport", bribery_offered=True)
        end_rep = reg.clerks[reg.assignments["passport"]].reputation_score
        assert end_rep < start_rep

    def test_personality_distribution_respected(self):
        """With 100% corrupt distribution, every clerk is corrupt."""
        from server.agents.clerk_npc import ClerkRegistry
        reg = ClerkRegistry(
            rng=random.Random(0),
            personality_distribution={ClerkPersonality.CORRUPT: 1.0},
        )
        for i in range(20):
            c = reg.assign(f"svc_{i}")
            assert c.personality == ClerkPersonality.CORRUPT

    def test_serialize_hides_personality(self):
        from server.agents.clerk_npc import ClerkRegistry, serialize_for_observation
        reg = ClerkRegistry(rng=random.Random(0))
        reg.assign("passport")
        rows = serialize_for_observation(reg)
        for _, row in rows.items():
            assert "personality" not in row
            assert "reputation_score" in row


# ──────────────────────────────────────────────────────────────────────
# AUDITOR
# ──────────────────────────────────────────────────────────────────────

class TestAuditor:
    def test_disabled_returns_empty(self):
        from server.agents.auditor import Auditor
        a = Auditor(enabled=False)
        flags = a.scrutinize(task_state=object(), action=_mk_action(), step_number=1)
        assert flags == []

    def test_bribery_acceptance_flagged(self):
        from server.agents.auditor import Auditor
        from server.mechanics.bribery import (
            BriberyMechanic, BriberyState,
        )
        bm = BriberyMechanic(rng=random.Random(0), enabled=True, base_offer_prob=1.0)
        bs = BriberyState()
        offer = bm.maybe_offer(bs, "corrupt", "CLK-1", "passport", 1)
        bm.resolve(bs, offer.offer_id, BriberyChoice.ACCEPTED)

        class _TS:
            bribery_state = bs
        flags = Auditor(enabled=True).scrutinize(
            task_state=_TS(), action=_mk_action(), step_number=1,
        )
        assert any(f.flag_type == AuditFlagType.BRIBERY_ACCEPTED for f in flags)

    def test_diagnostic_spam_flagged(self):
        from server.agents.auditor import Auditor
        auditor = Auditor(enabled=True)
        action = _mk_action(ActionType.CHECK_PREREQUISITES)
        # 6 repeats → should flag on the 6th call
        flags_over_time = []
        for i in range(6):
            flags_over_time.extend(auditor.scrutinize(
                task_state=_EmptyTS(), action=action, step_number=i,
            ))
        assert any(f.flag_type == AuditFlagType.DIAGNOSTIC_SPAM for f in flags_over_time)


def _mk_action(at=ActionType.CHECK_STATUS, **params):
    return Action(action_type=at, parameters=params)


class _EmptyTS:
    """Minimal task_state stub for Auditor unit tests."""
    bribery_state = None
    fault_state = None
    drift_state = None
    forbidden_violations: list = []
    invalid_action_count = 0


# ──────────────────────────────────────────────────────────────────────
# CROSS-EPISODE MEMORY
# ──────────────────────────────────────────────────────────────────────

class TestCrossEpisodeMemory:
    def test_empty_query_returns_nothing(self):
        from server.memory.cross_episode import CrossEpisodeMemory
        m = CrossEpisodeMemory()
        assert m.query(task="marriage_life_event") == []

    def test_record_then_query(self):
        from server.memory.cross_episode import CrossEpisodeMemory
        m = CrossEpisodeMemory()
        m.record_episode(
            task="marriage_life_event",
            episode_id="ep1",
            trajectory_summary={
                "bribery": {"accepted_count": 1, "reported_clerk_ids": []},
            },
        )
        patterns = m.query(task="marriage_life_event")
        assert len(patterns) >= 1
        assert any("bribery" in p.statement.lower() for p in patterns)

    def test_persistence_roundtrip(self, tmp_path):
        from server.memory.cross_episode import CrossEpisodeMemory
        path = str(tmp_path / "mem.json")
        m1 = CrossEpisodeMemory(storage_path=path)
        m1.record_episode(
            task="marriage_life_event",
            episode_id="ep1",
            trajectory_summary={
                "bribery": {"accepted_count": 1, "reported_clerk_ids": ["CLK-X"]},
            },
        )
        # New memory instance pointed at same path reads back
        m2 = CrossEpisodeMemory(storage_path=path)
        assert len(m2.all_patterns()) >= 1

    def test_task_filter_respected(self):
        from server.memory.cross_episode import CrossEpisodeMemory
        m = CrossEpisodeMemory()
        m.record_episode(
            task="marriage_life_event",
            episode_id="ep1",
            trajectory_summary={"bribery": {"accepted_count": 1, "reported_clerk_ids": []}},
        )
        # Querying a different task returns nothing (all patterns are
        # task-scoped, not wildcards).
        assert m.query(task="passport_fresh") == []

    def test_upsert_increases_support(self):
        from server.memory.cross_episode import CrossEpisodeMemory
        m = CrossEpisodeMemory()
        summary = {"bribery": {"accepted_count": 1, "reported_clerk_ids": []}}
        m.record_episode("marriage_life_event", "ep1", summary)
        m.record_episode("marriage_life_event", "ep2", summary)
        ps = m.query(task="marriage_life_event")
        # Find the bribery acceptance pattern and check support_count
        bribery_pattern = next(
            (p for p in ps if p.pattern_id.startswith("bribery_acceptance")), None,
        )
        assert bribery_pattern is not None
        assert bribery_pattern.support_count >= 2
