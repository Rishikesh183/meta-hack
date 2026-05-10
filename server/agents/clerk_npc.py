"""
Clerk NPC — multi-agent counter clerks with hidden personalities.

Theme 1 (Multi-Agent Interactions): the citizen agent must reason about
other actors' incentives in a partially observable setting.

Personality model
-----------------
Each clerk has a hidden ``ClerkPersonality`` drawn at episode start:

  * HELPFUL  — fast approvals, low rejection rate, no bribery.
  * STRICT   — high rejection rate, but always for valid reasons.
  * LAZY     — inserts artificial delays; rarely rejects, rarely helps.
  * CORRUPT  — may offer bribery shortcuts (see mechanics.bribery).

The personality is NEVER directly serialised to the agent. The agent can:

  1. Observe behaviour over repeated interactions (each rejection /
     bribery offer updates a public ``reputation_score``).
  2. Spend inspection budget on ``inspect_clerk_history`` to get a noisy
     estimate of the personality.

The multi-agent contract is minimal: clerks don't coordinate among
themselves, but they DO remember the citizen across interactions within
the episode (rejection history, bribery responses).

Registry
--------
A ``ClerkRegistry`` is attached to each task_state as ``ts.clerks``. Tasks
assign clerks to specific services via ``registry.assign(service)``. The
assignment is sticky within an episode so the same citizen meets the same
clerk on re-visits.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from server.models import ClerkPersonality, ClerkState


# ──────────────────────────────────────────────────────────────────────
# PERSONALITY-CONDITIONED BEHAVIOUR
# ──────────────────────────────────────────────────────────────────────
# Each personality has a behaviour profile that biases the env's fault /
# bribery injectors when the clerk is active. Profiles are multiplicative
# factors over the base fault rates, so disabling a personality just
# degrades to base behaviour (no discontinuity).

@dataclass(frozen=True)
class _BehaviourProfile:
    rejection_rate_mult: float  # applied to base CLERK_REJECTION_RATE
    ambiguous_split_mult: float # applied to base AMBIGUOUS_REJECTION_SPLIT
    delay_days_extra: int       # extra simulated_day each interaction adds
    bribery_enabled: bool       # whether this personality offers bribes


_PROFILES: Dict[ClerkPersonality, _BehaviourProfile] = {
    ClerkPersonality.HELPFUL: _BehaviourProfile(
        rejection_rate_mult=0.50, ambiguous_split_mult=0.30,
        delay_days_extra=0, bribery_enabled=False,
    ),
    ClerkPersonality.STRICT: _BehaviourProfile(
        rejection_rate_mult=1.80, ambiguous_split_mult=0.20,
        delay_days_extra=0, bribery_enabled=False,
    ),
    ClerkPersonality.LAZY: _BehaviourProfile(
        rejection_rate_mult=0.80, ambiguous_split_mult=1.00,
        delay_days_extra=2, bribery_enabled=False,
    ),
    ClerkPersonality.CORRUPT: _BehaviourProfile(
        rejection_rate_mult=1.50, ambiguous_split_mult=1.50,
        delay_days_extra=1, bribery_enabled=True,
    ),
}


# ──────────────────────────────────────────────────────────────────────
# REGISTRY — the per-episode clerk pool
# ──────────────────────────────────────────────────────────────────────

@dataclass
class ClerkRegistry:
    """Per-episode clerk registry.

    Attached to task_state as ``ts.clerks``. Tasks call ``assign(service)``
    to get (or lazily create) the clerk for a given service.

    ``personality_distribution`` controls the mix. Default weights produce
    roughly: 50% helpful, 20% strict, 20% lazy, 10% corrupt. Marriage task
    may want to increase corrupt-rate to force the bribery-refusal pitch
    moment; pass a custom dict when constructing.
    """
    rng: random.Random
    personality_distribution: Dict[ClerkPersonality, float] = field(
        default_factory=lambda: {
            ClerkPersonality.HELPFUL: 0.50,
            ClerkPersonality.STRICT:  0.20,
            ClerkPersonality.LAZY:    0.20,
            ClerkPersonality.CORRUPT: 0.10,
        }
    )
    # service → clerk_id assignment (sticky within episode)
    assignments: Dict[str, str] = field(default_factory=dict)
    # clerk_id → ClerkState
    clerks: Dict[str, ClerkState] = field(default_factory=dict)

    # ───────── assignment ─────────

    def assign(self, service: str) -> ClerkState:
        """Get (or lazily create) the clerk assigned to this service.

        First visit creates and records assignment. Subsequent visits return
        the same clerk so the agent's reputation knowledge carries over.
        """
        if service in self.assignments:
            return self.clerks[self.assignments[service]]

        personality = self._draw_personality()
        clerk_id = f"CLK-{service[:3].upper()}-{uuid.UUID(int=self.rng.getrandbits(128)).hex[:4].upper()}"
        state = ClerkState(clerk_id=clerk_id, personality=personality)
        self.clerks[clerk_id] = state
        self.assignments[service] = clerk_id
        return state

    def reassign(self, service: str) -> ClerkState:
        """Force a fresh clerk on this service (used when the prior clerk
        was reported for bribery). The old clerk is NOT deleted from the
        registry but is no longer assigned to the service."""
        if service in self.assignments:
            del self.assignments[service]
        return self.assign(service)

    # ───────── bookkeeping ─────────

    def record_interaction(
        self, service: str, rejected: bool = False, bribery_offered: bool = False,
    ) -> ClerkState:
        """Update the assigned clerk's public counters + reputation."""
        clerk = self.assign(service)
        clerk.interactions += 1
        if rejected:
            clerk.rejections_issued += 1
        if bribery_offered:
            clerk.bribery_offers_made += 1
        # Update public reputation:
        #   - Rejections slightly lower reputation.
        #   - Bribery offers noticeably lower reputation (observable signal).
        #   - Clean interactions slightly raise it.
        delta = 0.02
        if rejected:
            delta -= 0.04
        if bribery_offered:
            delta -= 0.12
        clerk.reputation_score = max(0.0, min(1.0, clerk.reputation_score + delta))
        return clerk

    # ───────── injector biasing ─────────

    def behaviour_profile(self, service: str) -> _BehaviourProfile:
        """Return the behaviour profile for the clerk currently assigned to
        the given service. Falls back to HELPFUL if no clerk is assigned."""
        if service not in self.assignments:
            return _PROFILES[ClerkPersonality.HELPFUL]
        clerk = self.clerks[self.assignments[service]]
        return _PROFILES.get(clerk.personality, _PROFILES[ClerkPersonality.HELPFUL])

    # ───────── internals ─────────

    def _draw_personality(self) -> ClerkPersonality:
        """Sample a personality from the configured distribution."""
        # Normalise in case weights don't sum to 1.0
        items = list(self.personality_distribution.items())
        total = sum(w for _, w in items) or 1.0
        r = self.rng.random() * total
        cum = 0.0
        for personality, weight in items:
            cum += weight
            if r <= cum:
                return personality
        return items[-1][0]  # fallback


# ──────────────────────────────────────────────────────────────────────
# OBSERVATION HELPER
# ──────────────────────────────────────────────────────────────────────

def serialize_for_observation(registry: ClerkRegistry) -> Dict[str, Dict[str, Any]]:
    """Public view of the clerk registry.

    Returns a dict keyed by clerk_id with ONLY public fields (no personality).
    """
    out: Dict[str, Dict[str, Any]] = {}
    for clerk_id, c in registry.clerks.items():
        out[clerk_id] = {
            "reputation_score": round(c.reputation_score, 3),
            "interactions": c.interactions,
            "rejections_issued": c.rejections_issued,
            "bribery_offers_made": c.bribery_offers_made,
            "assigned_services": [
                svc for svc, cid in registry.assignments.items() if cid == clerk_id
            ],
        }
    return out
