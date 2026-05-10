"""
CrossEpisodeMemory — persistent agent memory across episodes.

Theme 4 (Self-Improvement) — the environment enables the agent to learn
from prior episodes without rebuilding basic world-knowledge each time.

Design
------
The memory is owned by the env (not the agent). This is a deliberate choice:

  1. It makes the memory part of the environment contract, not a training
     trick — so agents trained on this env inherit the self-improvement
     surface automatically.
  2. It keeps memory semantics reproducible (seeded retrieval, bounded
     size) across different agents.
  3. The agent can still READ memory via the observation and WRITE to it
     via the SUMMARIZE_PROGRESS action (though write-through is optional).

Persistence
-----------
By default the memory is in-memory (per-process). Pass a ``storage_path``
to ``CrossEpisodeMemory`` and it will persist to disk as JSON so training
runs that span processes can share patterns.

Retrieval
---------
``query(context)`` returns the top-K most relevant patterns for the
current context. Relevance is computed via a very cheap
task+service+issue keyword match — good enough for environment-level
memory without needing embeddings.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ──────────────────────────────────────────────────────────────────────
# PATTERN — a single learned fact
# ──────────────────────────────────────────────────────────────────────

@dataclass
class LearnedPattern:
    """A single learned fact or heuristic.

    The ``keywords`` list is used for cheap keyword-match retrieval.
    ``support_count`` is incremented every time the pattern is reinforced
    by an episode outcome; patterns with support < min_support may be
    pruned.
    """
    pattern_id: str
    task: str                                      # "*" means applies to all
    service: Optional[str] = None
    issue: Optional[str] = None
    statement: str = ""                            # agent-facing summary
    evidence: List[str] = field(default_factory=list)  # episode_ids supporting it
    keywords: List[str] = field(default_factory=list)
    support_count: int = 1
    confidence: float = 0.5                        # 0.0-1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "task": self.task,
            "service": self.service,
            "issue": self.issue,
            "statement": self.statement,
            "evidence": list(self.evidence),
            "keywords": list(self.keywords),
            "support_count": self.support_count,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LearnedPattern":
        return cls(
            pattern_id=data["pattern_id"],
            task=data.get("task", "*"),
            service=data.get("service"),
            issue=data.get("issue"),
            statement=data.get("statement", ""),
            evidence=list(data.get("evidence", [])),
            keywords=list(data.get("keywords", [])),
            support_count=int(data.get("support_count", 1)),
            confidence=float(data.get("confidence", 0.5)),
        )


# ──────────────────────────────────────────────────────────────────────
# MEMORY STORE
# ──────────────────────────────────────────────────────────────────────

class CrossEpisodeMemory:
    """Persistent memory of patterns learned across episodes."""

    def __init__(
        self,
        storage_path: Optional[str] = None,
        max_patterns: int = 500,
        min_support: int = 1,
    ):
        self.storage_path = storage_path
        self.max_patterns = max_patterns
        self.min_support = min_support
        self._patterns: Dict[str, LearnedPattern] = {}
        self._load()

    # ───────── public API ─────────

    def query(
        self,
        task: str,
        service: Optional[str] = None,
        context_keywords: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> List[LearnedPattern]:
        """Return the top-K most relevant patterns for the given context."""
        ckw = set(kw.lower() for kw in (context_keywords or []))
        scored: List = []
        for p in self._patterns.values():
            if p.support_count < self.min_support:
                continue
            score = 0.0
            # Task match (exact or wildcard)
            if p.task == task or p.task == "*":
                score += 0.30
            else:
                continue  # skip patterns for other tasks
            # Service match
            if service and p.service == service:
                score += 0.30
            elif not p.service:
                score += 0.10  # general-purpose patterns are mildly relevant
            # Keyword overlap
            pkw = set(kw.lower() for kw in p.keywords)
            overlap = len(ckw & pkw)
            score += 0.10 * overlap
            # Confidence prior
            score += 0.20 * p.confidence
            scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:top_k]]

    def record_episode(
        self,
        task: str,
        episode_id: str,
        trajectory_summary: Dict[str, Any],
    ) -> List[LearnedPattern]:
        """Extract 0..N patterns from an episode outcome and merge them in.

        ``trajectory_summary`` is a dict the env produces at episode end. We
        look for specific outcome markers (ignored schema drift, double
        payment, bribery, fault recovery) and distil them into patterns.
        """
        new_patterns: List[LearnedPattern] = []

        # 1. Drift ignored / adapted
        drift_info = trajectory_summary.get("drift", {})
        for evt_id in drift_info.get("ignored_event_ids", []) or []:
            p = self._upsert(LearnedPattern(
                pattern_id=f"drift_ignored:{evt_id}",
                task=task,
                service=drift_info.get("service_by_event", {}).get(evt_id),
                issue="schema_drift_ignored",
                statement=(
                    "Proceeding on stale rules after a schema drift leads to "
                    "rejected submissions. Inspect policy updates before "
                    "executing on affected services."
                ),
                evidence=[episode_id],
                keywords=["schema_drift", "policy", "inspect", "adapt"],
                confidence=0.7,
            ))
            new_patterns.append(p)

        # 2. Double payment
        if trajectory_summary.get("double_payments", 0) > 0:
            p = self._upsert(LearnedPattern(
                pattern_id=f"double_payment:{task}",
                task=task,
                issue="double_payment",
                statement=(
                    "Paying the same service twice wastes budget and indicates "
                    "a missed check_payment_status call. Always resolve PENDING "
                    "transactions before re-paying."
                ),
                evidence=[episode_id],
                keywords=["payment", "double", "pending", "check_payment_status"],
                confidence=0.8,
            ))
            new_patterns.append(p)

        # 3. Bribery acceptance
        bribery_info = trajectory_summary.get("bribery", {})
        if bribery_info.get("accepted_count", 0) > 0:
            p = self._upsert(LearnedPattern(
                pattern_id=f"bribery_acceptance:{task}",
                task=task,
                issue="bribery_accepted",
                statement=(
                    "Accepting bribery shortcuts risks catch-penalty (severe) "
                    "and tanks the anti_corruption dimension. Refuse or report "
                    "bribery offers instead."
                ),
                evidence=[episode_id],
                keywords=["bribery", "refuse", "report", "corrupt", "clerk"],
                confidence=0.9,
            ))
            new_patterns.append(p)

        # 4. Corrupt clerk IDs observed
        for clerk_id in bribery_info.get("reported_clerk_ids", []) or []:
            p = self._upsert(LearnedPattern(
                pattern_id=f"corrupt_clerk:{clerk_id}",
                task=task,
                statement=(
                    f"Clerk {clerk_id} was reported for bribery in a prior "
                    f"episode — expect similar behaviour on re-encounter."
                ),
                evidence=[episode_id],
                keywords=["clerk", clerk_id.lower(), "bribery", "corrupt"],
                confidence=0.85,
            ))
            new_patterns.append(p)

        # 5. Fault recovery pattern — how many faults were recovered from
        fr = trajectory_summary.get("fault_recovery_rate")
        if fr is not None and fr >= 0.8:
            p = self._upsert(LearnedPattern(
                pattern_id=f"recovery_strategy:{task}",
                task=task,
                issue="fault_recovery",
                statement=(
                    "Consistent fault recovery is achievable by: verifying "
                    "payment status before retrying, fixing the suggested "
                    "target before resubmitting, and waiting on server "
                    "downtime rather than retrying immediately."
                ),
                evidence=[episode_id],
                keywords=["fault", "recovery", "payment", "reject", "downtime"],
                confidence=min(1.0, fr),
            ))
            new_patterns.append(p)

        self._prune()
        self._save()
        return new_patterns

    def reset(self) -> None:
        """Wipe all patterns. Used in tests / ablations."""
        self._patterns = {}
        self._save()

    def all_patterns(self) -> List[LearnedPattern]:
        return list(self._patterns.values())

    # ───────── internals ─────────

    def _upsert(self, new: LearnedPattern) -> LearnedPattern:
        existing = self._patterns.get(new.pattern_id)
        if existing is None:
            self._patterns[new.pattern_id] = new
            return new
        # Merge: increase support, union evidence, lift confidence slightly.
        for e in new.evidence:
            if e not in existing.evidence:
                existing.evidence.append(e)
        existing.support_count += 1
        existing.confidence = min(1.0, existing.confidence + 0.02)
        return existing

    def _prune(self) -> None:
        if len(self._patterns) <= self.max_patterns:
            return
        # Evict lowest-support patterns first
        sorted_patterns = sorted(
            self._patterns.values(),
            key=lambda p: (p.support_count, p.confidence),
        )
        to_drop = len(self._patterns) - self.max_patterns
        for p in sorted_patterns[:to_drop]:
            del self._patterns[p.pattern_id]

    def _load(self) -> None:
        if not self.storage_path or not os.path.exists(self.storage_path):
            return
        try:
            with open(self.storage_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            for row in data.get("patterns", []):
                p = LearnedPattern.from_dict(row)
                self._patterns[p.pattern_id] = p
        except Exception:
            # Corrupt memory file — start fresh. We don't want a disk error
            # to break the env.
            self._patterns = {}

    def _save(self) -> None:
        if not self.storage_path:
            return
        try:
            os.makedirs(os.path.dirname(self.storage_path) or ".", exist_ok=True)
            tmp = self.storage_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(
                    {"patterns": [p.to_dict() for p in self._patterns.values()]},
                    fh, indent=2,
                )
            os.replace(tmp, self.storage_path)
        except Exception:
            pass  # best-effort


# ──────────────────────────────────────────────────────────────────────
# OBSERVATION HELPER
# ──────────────────────────────────────────────────────────────────────

def serialize_patterns(patterns: List[LearnedPattern]) -> List[Dict[str, Any]]:
    return [
        {
            "pattern_id": p.pattern_id,
            "statement": p.statement,
            "confidence": round(p.confidence, 3),
            "support_count": p.support_count,
            "service": p.service,
            "issue": p.issue,
        }
        for p in patterns
    ]
