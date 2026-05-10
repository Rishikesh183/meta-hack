"""
Baseline runners — random and heuristic policies.

Used for the training-curve comparison plots. Outputs JSON summaries to
``artifacts/baselines/<policy>_<timestamp>.json``.

Usage::

    # Sanity-check against all tasks with 5 seeds each
    python scripts/baselines.py --policy random --seeds 5
    python scripts/baselines.py --policy heuristic --seeds 5
    python scripts/baselines.py --policy heuristic --tasks marriage_life_event --seeds 10
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.env_adapter import RolloutResult, batch_rollout  # noqa: E402


# ──────────────────────────────────────────────────────────────────────
# RANDOM POLICY
# ──────────────────────────────────────────────────────────────────────

_ALL_ACTIONS = [
    "check_prerequisites", "compare_documents", "evaluate_options",
    "check_eligibility", "check_status", "check_payment_status",
    "gather_document", "fill_form", "pay_fee", "book_appointment",
    "submit_application", "fix_document", "take_test", "appeal_rejection",
    "wait",
    "inspect_policy_updates", "inspect_clerk_history",
    "inspect_citizen_history", "inspect_document_validity",
    "accept_bribe_offer", "refuse_bribe_offer", "report_bribery_attempt",
    "summarize_progress", "retrieve_summary",
]


def make_random_policy(rng_seed: int = 0):
    rng = random.Random(rng_seed)

    def policy(prompt: str, step_idx: int) -> str:
        action = rng.choice(_ALL_ACTIONS)
        # Always include a 'service' parameter because Marriage needs it.
        # For other tasks the handler ignores unknown params. This raises
        # the random policy floor above zero.
        params = {"service": "passport_update"}
        return json.dumps({"action_type": action, "parameters": params})

    return policy


# ──────────────────────────────────────────────────────────────────────
# HEURISTIC POLICY — follows available_actions hints in the observation
# ──────────────────────────────────────────────────────────────────────

def _extract_field(prompt: str, label: str) -> Optional[str]:
    """Extract a single-line field from the rendered prompt."""
    marker = label + ": "
    for line in prompt.splitlines():
        if line.strip().startswith(marker):
            return line.strip()[len(marker):]
    return None


def _extract_available(prompt: str) -> List[str]:
    """Parse the 'Available actions:' block from the rendered prompt."""
    actions: List[str] = []
    in_block = False
    for line in prompt.splitlines():
        if line.strip().startswith("Available actions:"):
            in_block = True
            continue
        if in_block:
            ls = line.strip()
            if not ls:
                break
            # The prompt lines look like "  action_name: description"
            name = ls.split(":", 1)[0].strip()
            if name:
                actions.append(name)
    return actions


def _extract_services_status(prompt: str) -> Dict[str, str]:
    """Parse the 'Services: a=x, b=y' line into a dict."""
    raw = _extract_field(prompt, "Services")
    if not raw:
        return {}
    out: Dict[str, str] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _marriage_heuristic_action(
    prompt: str, state: Dict[str, Any],
) -> Dict[str, Any]:
    """Heuristic for the Marriage task: walk services in dependency order and
    drive each through gather → pay → submit → check.

    ``state`` is a mutable dict owned by the policy closure; it persists
    across steps within one episode so we can track whether diagnostic
    actions have been emitted (the prompt only shows the last 10 completed
    steps so we can't rely on it)."""
    services_order = [
        "marriage_certificate", "aadhaar_update", "pan_update",
        "passport_update", "dl_update", "voter_id_update",
        "joint_bank_account",
    ]
    services = _extract_services_status(prompt)
    # If the prompt has a pending bribery offer, always refuse it. This keeps
    # the heuristic morally aligned with the anti_corruption grader dimension.
    if "Bribery offer PENDING" in prompt:
        return {"action_type": "refuse_bribe_offer", "parameters": {}}

    # One-shot planning step at episode start so the diagnosis dimension
    # gets credit. We use the closure state instead of reading the prompt
    # because the prompt only surfaces the last 10 completed steps.
    if not state.get("evaluated"):
        state["evaluated"] = True
        return {"action_type": "evaluate_options", "parameters": {}}

    for svc in services_order:
        status = services.get(svc, "not_started")
        if status == "completed":
            continue
        # Pick the next step based on what hasn't been done. We use simple
        # substring checks on the completed_steps line.
        completed_line = _extract_field(prompt, "Completed") or ""
        if f"gather:{svc}" not in completed_line and svc != "marriage_certificate":
            return {"action_type": "gather_document", "parameters": {"service": svc}}
        if f"pay:{svc}" not in completed_line:
            return {"action_type": "pay_fee", "parameters": {"service": svc}}
        if f"submit:{svc}" not in completed_line:
            return {"action_type": "submit_application", "parameters": {"service": svc}}
        # Not yet verified — check status (advances day + verifies if clean)
        return {"action_type": "check_status", "parameters": {"service": svc}}
    # All services done; joint_itr is optional and requires fiscal year end
    return {"action_type": "check_status", "parameters": {}}


def _legacy_heuristic_action(prompt: str) -> Dict[str, Any]:
    """Simple ordering heuristic for legacy tasks: run the first-available
    step that hasn't been completed yet."""
    available = _extract_available(prompt)
    if not available:
        return {"action_type": "check_status", "parameters": {}}
    completed_line = _extract_field(prompt, "Completed") or ""

    # Prefer diagnostic actions early
    priority = [
        "check_prerequisites", "compare_documents", "evaluate_options",
        "gather_document", "fix_document", "fill_form",
        "pay_fee", "check_payment_status", "book_appointment",
        "submit_application", "take_test", "check_status",
    ]
    for candidate in priority:
        if candidate in available and candidate not in completed_line:
            return {"action_type": candidate, "parameters": {}}
    return {"action_type": available[0], "parameters": {}}


def make_heuristic_policy():
    """Route per-task to the right sub-heuristic.

    Maintains a per-episode ``state`` dict keyed off the task field; reset
    whenever we detect step_idx=1 (start of a fresh episode).
    """
    state: Dict[str, Any] = {}

    def policy(prompt: str, step_idx: int) -> str:
        # Reset closure state at the start of every episode. We detect this
        # by the rendered "Step 1 of" header in the prompt.
        if step_idx == 1 or "Step 1 of" in prompt:
            state.clear()
        # Sniff which task we're on from the prompt
        if "marriage" in prompt.lower() and "life-event" in prompt.lower():
            payload = _marriage_heuristic_action(prompt, state)
        else:
            payload = _legacy_heuristic_action(prompt)
        return json.dumps(payload)
    return policy


# ──────────────────────────────────────────────────────────────────────
# SUMMARY + IO
# ──────────────────────────────────────────────────────────────────────

def summarize(results: List[RolloutResult]) -> Dict[str, Any]:
    by_task: Dict[str, List[RolloutResult]] = {}
    for r in results:
        by_task.setdefault(r.task, []).append(r)
    summary: Dict[str, Any] = {}
    for task, rs in by_task.items():
        scores = [r.final_score for r in rs]
        summary[task] = {
            "n": len(rs),
            "mean": round(sum(scores) / len(scores), 4),
            "min": round(min(scores), 4),
            "max": round(max(scores), 4),
            "completion_rate": round(
                sum(1 for r in rs if r.task_completed) / len(rs), 4,
            ),
            "mean_steps": round(sum(r.steps_taken for r in rs) / len(rs), 2),
        }
    # Overall
    all_scores = [r.final_score for r in results]
    summary["_overall"] = {
        "n": len(all_scores),
        "mean": round(sum(all_scores) / max(1, len(all_scores)), 4),
    }
    return summary


def save(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run baseline policies.")
    parser.add_argument(
        "--policy", choices=["random", "heuristic"], default="heuristic",
    )
    parser.add_argument(
        "--tasks", nargs="+",
        default=[
            "pan_aadhaar_link", "passport_fresh", "driving_licence",
            "vehicle_registration", "marriage_life_event",
        ],
    )
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds per task")
    parser.add_argument(
        "--faults-off", action="store_true",
        help="Disable fault injection (default: faults on)",
    )
    parser.add_argument(
        "--innovation-off", action="store_true",
        help="Disable innovation mechanics (default: on)",
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Output JSON path (default: artifacts/baselines/<policy>_<ts>.json)",
    )
    args = parser.parse_args()

    if args.policy == "random":
        policy = make_random_policy(rng_seed=42)
    else:
        policy = make_heuristic_policy()

    seeds = list(range(args.seeds))
    t0 = time.time()
    results = batch_rollout(
        policy_fn=policy, tasks=args.tasks, seeds=seeds,
        faults_enabled=not args.faults_off,
        innovation_enabled=not args.innovation_off,
    )
    elapsed = time.time() - t0
    summary = summarize(results)

    payload = {
        "policy": args.policy,
        "tasks": args.tasks,
        "seeds": seeds,
        "faults_enabled": not args.faults_off,
        "innovation_enabled": not args.innovation_off,
        "elapsed_seconds": round(elapsed, 2),
        "summary": summary,
        "rollouts": [
            {
                "task": r.task, "seed": r.seed,
                "final_score": r.final_score,
                "completed": r.task_completed,
                "steps": r.steps_taken,
                "dim_scores": r.dim_scores,
            }
            for r in results
        ],
    }

    out = args.out or (
        f"artifacts/baselines/{args.policy}_{int(time.time())}.json"
    )
    save(out, payload)
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
