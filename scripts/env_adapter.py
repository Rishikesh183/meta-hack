"""
Python-native environment adapter for training / evaluation.

Wraps ``server.env.GovtServicesEnv`` in a simple text-in / text-out loop
so it can be driven directly from a training pipeline without going
through the HTTP server. The adapter:

  * Builds the same prompt the inference script uses (via `inference.build_prompt`)
    so training-time observations match evaluation-time observations.
  * Parses LLM output via the same parser.
  * Exposes ``reset()`` → prompt and ``step(text)`` → (prompt, reward, done, info).

This is the shim both `baselines.py` and `train.py` use.
"""

from __future__ import annotations

import os
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Ensure the repo root is importable (scripts/ run from repo root).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from server.env import GovtServicesEnv
from server.models import Action, ActionType

# Reuse the canonical prompt + action parser so training and inference
# agree on the observation format.
from inference import (  # type: ignore  (scripts-level import)
    SYSTEM_PROMPT,
    build_prompt,
    parse_action,
)


# ──────────────────────────────────────────────────────────────────────
# ROLLOUT RESULT
# ──────────────────────────────────────────────────────────────────────

@dataclass
class RolloutResult:
    """Full record of a single episode."""
    task: str
    seed: int
    steps_taken: int
    final_score: float
    task_completed: bool
    truncated: bool
    per_step_rewards: List[float] = field(default_factory=list)
    per_step_actions: List[str] = field(default_factory=list)
    dim_scores: Dict[str, float] = field(default_factory=dict)
    dim_weights: Dict[str, float] = field(default_factory=dict)
    prompts: List[str] = field(default_factory=list)         # optional; off by default
    completions: List[str] = field(default_factory=list)     # optional; off by default


# ──────────────────────────────────────────────────────────────────────
# ADAPTER
# ──────────────────────────────────────────────────────────────────────

class TextEnvAdapter:
    """Text-in / text-out wrapper around GovtServicesEnv.

    Example:
        adapter = TextEnvAdapter(task="marriage_life_event", seed=42)
        prompt, obs = adapter.reset()
        # LLM call: completion = llm(prompt)
        prompt, reward, done, info = adapter.step(completion)
    """

    def __init__(
        self,
        task: str = "pan_aadhaar_link",
        seed: int = 42,
        faults_enabled: bool = True,
        innovation_enabled: bool = True,
    ):
        self.task = task
        self.seed = seed
        self.env = GovtServicesEnv(
            seed=seed,
            faults_enabled=faults_enabled,
            innovation_enabled=innovation_enabled,
        )
        self._current_obs_dict: Dict[str, Any] = {}
        self._step_idx: int = 0
        self._last_reward: float = 0.0

    # ───────── lifecycle ─────────

    def reset(self) -> Tuple[str, Dict[str, Any]]:
        obs = self.env.reset(task=self.task, seed=self.seed)
        self._current_obs_dict = _obs_to_dict(obs)
        self._step_idx = 1
        self._last_reward = 0.0
        prompt = build_prompt(
            self._current_obs_dict, step_num=self._step_idx, last_reward=0.0,
        )
        return prompt, self._current_obs_dict

    def step(self, text: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        """Apply an LLM completion to the env. Returns (next_prompt, reward, done, info).

        Defensive boundary: any exception raised by action parsing, type
        coercion, or `env.step_for_http` is caught and converted into a
        zero-reward no-op step with an ``error`` field in ``info``. This
        protects rollouts against malformed completions (real or
        adversarial — e.g. dict/list values where strings are expected,
        over-long strings, injection payloads) so a single bad action
        cannot crash the entire episode.
        """
        try:
            action_type_str, parameters = parse_action(text)
        except Exception as e:  # defensive: parse_action should be total
            action_type_str, parameters = "check_status", {}
            _adapter_error = f"parse_failure: {type(e).__name__}: {e}"
        else:
            _adapter_error = None

        try:
            action_type = ActionType(action_type_str)
        except (ValueError, TypeError):
            # Unknown / malformed action → fall back to check_status (safe no-op-ish)
            action_type = ActionType.CHECK_STATUS

        # Sanitize parameters: task handlers assume scalar-ish values for
        # keys like "service", "target". Coerce non-JSON-scalars to their
        # string repr so `params.get("service") in SERVICES` returns False
        # instead of raising `TypeError: unhashable type`.
        safe_parameters = _sanitize_parameters(parameters or {})

        try:
            action = Action(action_type=action_type, parameters=safe_parameters)
            result = self.env.step_for_http(action)
        except Exception as e:  # env-level failure → safe zero-reward step
            self._step_idx += 1
            err = f"env_error: {type(e).__name__}: {e}"
            # Keep prior observation; treat as a no-op step
            prompt = build_prompt(
                self._current_obs_dict, step_num=self._step_idx,
                last_reward=0.0,
            )
            info = {
                "action_type": action_type.value,
                "error": err,
                "adapter_error": _adapter_error,
            }
            return prompt, 0.0, False, info

        self._current_obs_dict = _obs_to_dict(result.observation)
        self._last_reward = float(result.reward)
        self._step_idx += 1
        done = bool(result.done)
        info = dict(result.info or {})
        if _adapter_error is not None:
            info.setdefault("adapter_error", _adapter_error)
        # Next-step prompt
        next_prompt = build_prompt(
            self._current_obs_dict, step_num=self._step_idx,
            last_reward=self._last_reward,
        )
        return next_prompt, self._last_reward, done, info

    def current_prompt(self) -> str:
        return build_prompt(
            self._current_obs_dict, step_num=self._step_idx,
            last_reward=self._last_reward,
        )

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT


# ──────────────────────────────────────────────────────────────────────
# DRIVERS
# ──────────────────────────────────────────────────────────────────────

def rollout(
    policy_fn,
    task: str,
    seed: int,
    max_steps: Optional[int] = None,
    faults_enabled: bool = True,
    innovation_enabled: bool = True,
    record_text: bool = False,
) -> RolloutResult:
    """Play a single episode with the given policy.

    ``policy_fn`` is a callable ``(prompt: str, step_idx: int) -> str``
    returning the raw LLM completion text. ``record_text`` controls whether
    prompts and completions are retained on the RolloutResult (default off
    to save memory during large sweeps).
    """
    adapter = TextEnvAdapter(
        task=task, seed=seed,
        faults_enabled=faults_enabled, innovation_enabled=innovation_enabled,
    )
    prompt, _ = adapter.reset()

    prompts: List[str] = []
    completions: List[str] = []
    per_step_rewards: List[float] = []
    per_step_actions: List[str] = []

    truncated = False
    final_info: Dict[str, Any] = {}
    done = False
    step_cap = max_steps or _max_steps_for_task(task)
    for step_idx in range(1, step_cap + 1):
        if record_text:
            prompts.append(prompt)
        try:
            completion = policy_fn(prompt, step_idx)
        except Exception as e:
            completion = f'{{"action_type": "check_status", "parameters": {{}} }}  # policy error: {e}'
        if record_text:
            completions.append(completion)

        prompt, reward, done, info = adapter.step(completion)
        per_step_rewards.append(reward)
        per_step_actions.append(
            (info.get("action_type") or "").strip()
            or _extract_action_name(completion)
        )
        final_info = info
        if done:
            break
    else:
        truncated = True

    final_grade = final_info.get("final_grade") or {}
    dim_scores = {d["name"]: d["score"] for d in final_grade.get("breakdown", [])}
    dim_weights = {d["name"]: d["weight"] for d in final_grade.get("breakdown", [])}
    return RolloutResult(
        task=task, seed=seed,
        steps_taken=len(per_step_rewards),
        final_score=float(final_grade.get("score", per_step_rewards[-1] if per_step_rewards else 0.0)),
        task_completed=bool(final_grade.get("task_completed", False)),
        truncated=truncated,
        per_step_rewards=per_step_rewards,
        per_step_actions=per_step_actions,
        dim_scores=dim_scores,
        dim_weights=dim_weights,
        prompts=prompts,
        completions=completions,
    )


def batch_rollout(
    policy_fn,
    tasks: List[str],
    seeds: List[int],
    faults_enabled: bool = True,
    innovation_enabled: bool = True,
) -> List[RolloutResult]:
    """Cartesian-product rollout helper."""
    results: List[RolloutResult] = []
    for task in tasks:
        for seed in seeds:
            results.append(rollout(
                policy_fn=policy_fn, task=task, seed=seed,
                faults_enabled=faults_enabled,
                innovation_enabled=innovation_enabled,
            ))
    return results


# ──────────────────────────────────────────────────────────────────────
# UTILITIES
# ──────────────────────────────────────────────────────────────────────

_MAX_STEPS: Dict[str, int] = {
    "pan_aadhaar_link": 15,
    "passport_fresh": 25,
    "driving_licence": 30,
    "vehicle_registration": 35,
    "marriage_life_event": 100,
}


def _max_steps_for_task(task: str) -> int:
    return _MAX_STEPS.get(task, 30)


def _obs_to_dict(obs: Any) -> Dict[str, Any]:
    """Best-effort conversion of an Observation pydantic model to a plain dict."""
    if hasattr(obs, "model_dump"):
        return obs.model_dump()
    if hasattr(obs, "dict"):
        return obs.dict()
    return dict(obs) if isinstance(obs, dict) else {"raw": str(obs)}


_MAX_STR_LEN = 200  # cap on any single parameter string


def _sanitize_parameters(params: Any) -> Dict[str, Any]:
    """Coerce action parameters into a defensible shape.

    Task handlers assume ``params.get("service")`` / ``params.get("target")``
    yields hashable scalars (usually ``str``). Adversarial or malformed
    payloads can inject lists / dicts / None / very long strings which break
    downstream code (``TypeError: unhashable type: 'dict'`` etc.).

    Rules applied to each (key, value) pair:
      * keys must be strings ≤ 64 chars; otherwise dropped
      * values that are dict/list are replaced with their ``repr`` truncated
        to ``_MAX_STR_LEN``; they cannot be dict keys or set members
      * string values are truncated to ``_MAX_STR_LEN``
      * ``None``/``bool``/``int``/``float`` are passed through unchanged
      * any other type is replaced with ``repr(value)`` truncated
    """
    if not isinstance(params, dict):
        return {}

    clean: Dict[str, Any] = {}
    for k, v in params.items():
        if not isinstance(k, str) or len(k) > 64:
            continue
        if isinstance(v, (dict, list, tuple, set)):
            clean[k] = repr(v)[:_MAX_STR_LEN]
        elif isinstance(v, str):
            clean[k] = v[:_MAX_STR_LEN]
        elif v is None or isinstance(v, (bool, int, float)):
            clean[k] = v
        else:
            clean[k] = repr(v)[:_MAX_STR_LEN]
    return clean


def _extract_action_name(completion: str) -> str:
    """Cheap action-name extractor used for trajectory metadata."""
    lower = (completion or "").lower()
    for name in [
        "refuse_bribe_offer", "report_bribery_attempt", "accept_bribe_offer",
        "summarize_progress", "retrieve_summary",
        "inspect_policy_updates", "inspect_clerk_history",
        "inspect_citizen_history", "inspect_document_validity",
        "check_prerequisites", "compare_documents", "evaluate_options",
        "check_eligibility", "check_payment_status", "submit_application",
        "book_appointment", "appeal_rejection", "fix_document",
        "gather_document", "check_status", "fill_form", "pay_fee",
        "take_test", "wait",
    ]:
        if name in lower:
            return name
    return "unknown"
