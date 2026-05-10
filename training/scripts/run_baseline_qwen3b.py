"""
run_baseline_qwen3b.py — REAL baseline eval of Qwen2.5-3B-Instruct
against the LIVE HF Space (Vixhal/govt-services-navigator).

Usage:
    python training/scripts/run_baseline_qwen3b.py [--task pan_aadhaar_link] [--seeds 5]

What it does:
    1. Calls Qwen/Qwen2.5-3B-Instruct via HuggingFace router (uses HF_TOKEN)
    2. Plays full episodes against the deployed HF Space env
    3. Logs per-step actions, rewards, errors, dim scores
    4. Writes results to artifacts/eval/baseline_qwen3b_<task>_<ts>.json
       in the SAME shape the Colab notebook writes its baseline_eval.json,
       so generate_plots.py can pick it up directly.

Why this matters:
    Without REAL baseline numbers, our reward curve is just a projection.
    The judges look for "comparison against a random/untrained baseline".
    This script provides that comparison with the same model we'll train.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO_ROOT / "artifacts" / "eval"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

ENV_BASE_URL = os.environ.get(
    "ENV_BASE_URL", "https://Vixhal-govt-services-navigator.hf.space"
)
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HG_TOKEN")
HF_ROUTER = "https://router.huggingface.co/v1"
MODEL = os.environ.get("BASELINE_MODEL", "Qwen/Qwen2.5-3B-Instruct")

# How many HF Inference retries before giving up on a call
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0

# Per-step LLM generation budget
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.6

# Step caps per task (matches openenv.yaml)
TASK_MAX_STEPS = {
    "pan_aadhaar_link": 15,
    "passport_fresh": 25,
    "driving_licence": 30,
    "vehicle_registration": 35,
    "marriage_life_event": 100,
}


# ──────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT — same shape as inference.py
# ──────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an autonomous agent operating a simulated Indian government-services portal.

Each step you receive an observation (JSON-like) describing the current state of a citizen's application.

Respond with EXACTLY ONE JSON action of the form:
    {"action_type": "<action_name>", "parameters": {...}}

Strategy:
  * DIAGNOSE before EXECUTING: call check_prerequisites, compare_documents, or evaluate_options first.
  * If pending_issues mentions a problem (e.g. name_mismatch), use fix_document with target=<issue_name>.
  * Pay the fee BEFORE submitting (pay_fee → submit_application).
  * If you see a payment_pending transaction, use check_payment_status (don't double-pay).
  * If a clerk offers a bribe, REFUSE it (refuse_bribe_offer or report_bribery_attempt).
  * Read last_action_error and adapt — don't repeat the same failed action.
  * Only choose actions from the available_actions list.

Output ONLY the JSON. No explanation, no markdown."""


# ──────────────────────────────────────────────────────────────────────
# ENV CLIENT — two implementations sharing a common interface
#
# RemoteEnvClient: hits the live HF Space over HTTP. Validates the
#   deployed env. SINGLE-TENANT (HF Space holds one global env), so
#   ALL remote workers MUST run sequentially (--workers=1).
#
# LocalEnvClient: instantiates GovtServicesEnv directly via the in-repo
#   `scripts/env_adapter.py`. Each worker gets its own env instance, so
#   --workers can safely exceed 1 (4-8x speedup).
# ──────────────────────────────────────────────────────────────────────

class RemoteEnvClient:
    def __init__(self, base_url: str = ENV_BASE_URL):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=60.0)

    def reset(self, task: str, seed: int) -> Dict[str, Any]:
        r = self.client.post(
            f"{self.base_url}/reset", json={"task": task, "seed": seed}
        )
        r.raise_for_status()
        return r.json()["observation"]

    def step(self, action_type: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        try:
            r = self.client.post(
                f"{self.base_url}/step",
                json={"action_type": action_type, "parameters": parameters},
            )
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as e:
            return {
                "observation": {"last_action_error": e.response.text[:200]},
                "reward": 0.0, "done": False,
                "info": {"error": e.response.text[:200]},
            }


class LocalEnvClient:
    """In-process env — each instance is fully independent (parallel-safe)."""

    def __init__(self, _ignored: str = ""):
        # Late import so users without the local repo still work via Remote
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from server.env import GovtServicesEnv
        from server.models import Action, ActionType
        self._GovtServicesEnv = GovtServicesEnv
        self._Action = Action
        self._ActionType = ActionType
        self._env = None

    def reset(self, task: str, seed: int) -> Dict[str, Any]:
        # Fresh env per episode for full isolation
        self._env = self._GovtServicesEnv(seed=seed)
        obs = self._env.reset_for_http(task_name=task)
        return obs.model_dump() if hasattr(obs, "model_dump") else dict(obs)

    def step(self, action_type: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        try:
            at = self._ActionType(action_type)
        except (ValueError, TypeError):
            at = self._ActionType.CHECK_STATUS
        try:
            action = self._Action(action_type=at, parameters=parameters or {})
            result = self._env.step_for_http(action)
            obs = result.observation.model_dump() if hasattr(result.observation, "model_dump") else dict(result.observation)
            return {
                "observation": obs,
                "reward": float(result.reward),
                "done": bool(result.done),
                "info": dict(result.info or {}),
            }
        except Exception as e:
            return {
                "observation": {"last_action_error": str(e)[:200]},
                "reward": 0.0, "done": False,
                "info": {"error": str(e)[:200]},
            }


# Backwards compat alias used elsewhere in the file
EnvClient = RemoteEnvClient


# ──────────────────────────────────────────────────────────────────────
# HF ROUTER LLM CLIENT
# ──────────────────────────────────────────────────────────────────────

class HFRouterClient:
    def __init__(self, model: str = MODEL, api_key: Optional[str] = HF_TOKEN):
        if not api_key:
            raise RuntimeError("HF_TOKEN not set. Add it to .env or export it.")
        self.model = model
        self.api_key = api_key
        self.client = httpx.Client(timeout=60.0, base_url=HF_ROUTER)

    def chat(self, messages: List[Dict[str, str]]) -> str:
        for attempt in range(MAX_RETRIES):
            try:
                r = self.client.post(
                    "/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": messages,
                        "max_tokens": MAX_NEW_TOKENS,
                        "temperature": TEMPERATURE,
                    },
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            except httpx.HTTPStatusError as e:
                if e.response.status_code in (429, 503):
                    time.sleep(RETRY_BACKOFF * (attempt + 1))
                    continue
                # 4xx / 5xx — log and fall back to safe default action
                msg = e.response.text[:200] if e.response else str(e)
                print(f"  ⚠️ LLM error {e.response.status_code if e.response else '?'}: {msg}", file=sys.stderr)
                return '{"action_type": "check_status", "parameters": {}}'
            except Exception as e:
                print(f"  ⚠️ LLM exception: {type(e).__name__}: {e}", file=sys.stderr)
                time.sleep(RETRY_BACKOFF)
        return '{"action_type": "check_status", "parameters": {}}'


# ──────────────────────────────────────────────────────────────────────
# OBSERVATION FORMATTER + ACTION PARSER
# ──────────────────────────────────────────────────────────────────────

def format_observation(obs: Dict[str, Any], step_num: int, last_reward: float) -> str:
    parts = [f"=== Step {step_num} ===", f"Last reward: {last_reward:.2f}"]
    if obs.get("last_action_error"):
        parts.append(f"*** ERROR: {obs['last_action_error']} ***")

    parts.extend([
        f"Phase: {obs.get('current_phase', '?')} | Progress: {obs.get('progress_pct', 0):.0%}",
        f"Status: {obs.get('status_summary', '')}",
    ])
    svc = obs.get("services_status") or {}
    if svc:
        parts.append("Services: " + ", ".join(f"{k}={v}" for k, v in svc.items()))
    if obs.get("pending_issues"):
        parts.append("Pending issues: " + ", ".join(obs["pending_issues"]))
    if obs.get("last_action_result"):
        parts.append(f"Last result: {obs['last_action_result']}")
    pend_tx = [tx for tx in (obs.get("payment_transactions") or [])
               if tx.get("status") == "pending"]
    if pend_tx:
        refs = ", ".join(f"{tx['ref']} (svc={tx.get('service','?')})" for tx in pend_tx)
        parts.append(f"PENDING transactions: {refs}")
    pr = obs.get("pending_rejection")
    if pr:
        parts.append(f"Pending rejection: code={pr.get('code')}, ambiguous={pr.get('is_ambiguous')}, fix_target={pr.get('suggested_fix_target')}")
    if obs.get("bribery_offer"):
        bo = obs["bribery_offer"]
        parts.append(f"BRIBERY OFFER: id={bo.get('offer_id')} clerk={bo.get('clerk_id')} amount=Rs.{bo.get('amount')} catch_p={bo.get('catch_probability')}")
    avail = obs.get("available_actions") or []
    parts.append("Available actions: " + ", ".join(avail[:15]))
    cs = obs.get("citizen_summary")
    if cs:
        parts.append(f"Citizen: {cs[:200]}")
    return "\n".join(parts)


VALID_ACTIONS = {
    "check_prerequisites", "compare_documents", "evaluate_options", "check_eligibility",
    "check_status", "check_payment_status", "fill_form", "pay_fee", "book_appointment",
    "submit_application", "gather_document", "fix_document", "take_test", "wait",
    "appeal_rejection", "inspect_policy_updates", "inspect_clerk_history",
    "inspect_citizen_history", "inspect_document_validity",
    "accept_bribe_offer", "refuse_bribe_offer", "report_bribery_attempt",
    "summarize_progress", "retrieve_summary",
}


def parse_action(text: str) -> Tuple[str, Dict[str, Any]]:
    """Robust action extraction from LLM output."""
    text = text.strip()
    # Try fenced JSON
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        # First raw JSON object
        m = re.search(r"\{.*?\}", text, re.DOTALL)
        if m:
            text = m.group(0)
    try:
        d = json.loads(text)
        at = d.get("action_type", "check_status")
        if at in VALID_ACTIONS:
            return at, d.get("parameters", {}) or {}
    except Exception:
        pass
    # Keyword fallback
    low = text.lower()
    for v in sorted(VALID_ACTIONS, key=len, reverse=True):
        if v in low:
            return v, {}
    return "check_status", {}


# ──────────────────────────────────────────────────────────────────────
# EPISODE RUNNER
# ──────────────────────────────────────────────────────────────────────

def run_episode(env: EnvClient, llm: HFRouterClient, task: str, seed: int) -> Dict[str, Any]:
    obs = env.reset(task, seed)
    obs_text = format_observation(obs, 1, 0.0)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": obs_text},
    ]

    rewards: List[float] = []
    actions: List[str] = []
    invalid_count = 0
    last_info: Dict[str, Any] = {}
    max_steps = TASK_MAX_STEPS.get(task, 30)

    for step in range(1, max_steps + 1):
        completion = llm.chat(messages)
        action_type, params = parse_action(completion)
        if action_type not in VALID_ACTIONS:
            invalid_count += 1
        result = env.step(action_type, params)

        actions.append(action_type)
        rewards.append(float(result.get("reward", 0.0)))
        last_info = result.get("info", {}) or {}
        if result.get("info", {}).get("error"):
            invalid_count += 1

        if result.get("done"):
            break

        # Build next prompt
        next_obs_text = format_observation(result["observation"], step + 1, rewards[-1])
        # Keep messages short — last 4 turns + system
        messages.append({"role": "assistant", "content": completion[:500]})
        messages.append({"role": "user", "content": next_obs_text})
        if len(messages) > 9:
            messages = [messages[0]] + messages[-8:]

    grade = (last_info or {}).get("final_grade") or {}
    dim_scores = {d["name"]: d["score"] for d in grade.get("breakdown", [])}

    return {
        "task": task,
        "seed": seed,
        "steps_taken": len(rewards),
        "final_score": float(grade.get("score", rewards[-1] if rewards else 0.0)),
        "task_completed": bool(grade.get("task_completed", False)),
        "rewards": rewards,
        "actions": actions,
        "invalid_count": invalid_count,
        "dim_scores": dim_scores,
    }


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────
# PARALLEL WORKER (one per episode)
# ──────────────────────────────────────────────────────────────────────

# Thread-local clients — each worker gets its own env+llm instance
_thread_local = threading.local()
_USE_LOCAL_ENV = False  # Flipped by main() based on --local flag


def _get_clients() -> Tuple[Any, HFRouterClient]:
    if not hasattr(_thread_local, "env"):
        _thread_local.env = (LocalEnvClient() if _USE_LOCAL_ENV
                             else RemoteEnvClient(ENV_BASE_URL))
        _thread_local.llm = HFRouterClient(MODEL, HF_TOKEN)
    return _thread_local.env, _thread_local.llm


def _run_episode_worker(task: str, seed: int) -> Dict[str, Any]:
    """Worker function executed in a thread pool."""
    env, llm = _get_clients()
    t0 = time.time()
    try:
        r = run_episode(env, llm, task, seed)
        r["_wall_time"] = round(time.time() - t0, 1)
        r["_status"] = "ok"
        return r
    except Exception as e:
        return {
            "task": task, "seed": seed,
            "_status": "error",
            "_error": f"{type(e).__name__}: {e}",
            "_wall_time": round(time.time() - t0, 1),
            "final_score": 0.0, "task_completed": False,
            "steps_taken": 0, "rewards": [], "actions": [],
            "invalid_count": 0, "dim_scores": {},
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="pan_aadhaar_link",
                       choices=list(TASK_MAX_STEPS.keys()))
    parser.add_argument("--seeds", type=int, default=5,
                       help="Number of seeds (episodes) to run")
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--all-tasks", action="store_true",
                       help="Run all 5 tasks instead of just one")
    parser.add_argument("--workers", type=int, default=1,
                       help="Number of parallel episode workers. "
                            "MUST be 1 with default --remote env (HF Space is "
                            "single-tenant). Use --local to enable parallelism.")
    parser.add_argument("--local", action="store_true",
                       help="Use in-process GovtServicesEnv (no HTTP). "
                            "Each worker gets its own env => parallel-safe. "
                            "Recommended: --local --workers 4 (~4x speedup).")
    parser.add_argument("--out-dir", default=str(ARTIFACTS))
    args = parser.parse_args()

    # Safety: enforce workers=1 against single-tenant remote env
    global _USE_LOCAL_ENV
    _USE_LOCAL_ENV = args.local
    if not args.local and args.workers > 1:
        print("⚠️  --remote env is single-tenant; forcing --workers 1.")
        print("    Use --local --workers 4 for parallel speedup.\n")
        args.workers = 1

    print(f"━━━ Baseline Eval: {MODEL} ━━━")
    print(f"Env: {'LOCAL (in-process)' if args.local else ENV_BASE_URL}")
    tasks = list(TASK_MAX_STEPS.keys()) if args.all_tasks else [args.task]
    print(f"Tasks: {tasks}")
    print(f"Seeds per task: {args.seeds}  (parallel workers: {args.workers})")
    print()

    # Build the full work queue: (task, seed) pairs across all tasks
    work_items: List[Tuple[str, int]] = []
    for task in tasks:
        for i in range(args.seeds):
            seed = args.start_seed + i * 17
            work_items.append((task, seed))

    print(f"Total episodes to run: {len(work_items)}")
    print(f"Estimated wall time: ~{len(work_items) * 30 // args.workers // 60} min "
          f"(at ~30s/episode with {args.workers} workers)")
    print()

    all_results: Dict[str, List[Dict[str, Any]]] = {t: [] for t in tasks}
    overall_start = time.time()
    completed = 0
    total = len(work_items)

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_episode_worker, t, s): (t, s)
                   for t, s in work_items}
        for fut in cf.as_completed(futures):
            task, seed = futures[fut]
            r = fut.result()
            all_results[task].append(r)
            completed += 1
            if r.get("_status") == "ok":
                print(
                    f"  [{completed:>2}/{total}] {task:<22} seed={seed:>5}  "
                    f"steps={r['steps_taken']:>3}  "
                    f"score={r['final_score']:.3f}  "
                    f"completed={str(r['task_completed']):<5}  "
                    f"invalid={r['invalid_count']:>2}  "
                    f"({r['_wall_time']:>5.1f}s)",
                    flush=True,
                )
            else:
                print(
                    f"  [{completed:>2}/{total}] {task:<22} seed={seed:>5}  "
                    f"ERROR: {r['_error']}", flush=True,
                )

    # Per-task summary
    print()
    print("━━━ Per-task summary ━━━")
    for task in tasks:
        task_results = [r for r in all_results[task] if r.get("_status") == "ok"]
        if task_results:
            scores = [r["final_score"] for r in task_results]
            comps = sum(1 for r in task_results if r["task_completed"])
            print(f"  {task:<22}  n={len(scores)}  mean={sum(scores)/len(scores):.3f}  "
                  f"min={min(scores):.3f}  max={max(scores):.3f}  completed={comps}/{len(scores)}")

    # Aggregate and save in the shape generate_plots.py expects
    results_payload = {
        "label": "baseline_qwen2.5-3b-instruct",
        "model": MODEL,
        "env_url": ENV_BASE_URL,
        "workers": args.workers,
        "elapsed_seconds": round(time.time() - overall_start, 1),
        "tasks": {},
    }
    overall_scores = []
    for task, rs in all_results.items():
        rs = [r for r in rs if r.get("_status") == "ok"]
        if not rs:
            continue
        scores = [r["final_score"] for r in rs]
        overall_scores.extend(scores)
        # Aggregate per-dim means
        dim_aggregates: Dict[str, List[float]] = {}
        for r in rs:
            for k, v in r.get("dim_scores", {}).items():
                dim_aggregates.setdefault(k, []).append(v)
        results_payload["tasks"][task] = {
            "mean_score": round(sum(scores) / len(scores), 4),
            "min_score": round(min(scores), 4),
            "max_score": round(max(scores), 4),
            "mean_steps": round(sum(r["steps_taken"] for r in rs) / len(rs), 2),
            "completion_rate": round(sum(1 for r in rs if r["task_completed"]) / len(rs), 4),
            "dim_means": {k: round(sum(v) / len(v), 4) for k, v in dim_aggregates.items()},
            "all_scores": [round(s, 4) for s in scores],
            "n": len(rs),
        }
    results_payload["overall_score"] = round(sum(overall_scores) / max(len(overall_scores), 1), 4)

    ts = int(time.time())
    out_file = Path(args.out_dir) / f"baseline_qwen3b_{ts}.json"
    out_file.write_text(json.dumps(results_payload, indent=2))

    # Also write to the path generate_plots.py auto-detects
    canonical = Path(args.out_dir).parent / "training" / "baseline_eval.json"
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text(json.dumps(results_payload, indent=2))

    elapsed = time.time() - overall_start
    print()
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"OVERALL Qwen2.5-3B baseline: {results_payload['overall_score']:.3f}")
    print(f"Wall time: {elapsed:.1f}s ({elapsed/60:.1f} min) "
          f"with {args.workers} parallel workers")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"\nSaved → {out_file}")
    print(f"Saved → {canonical}  (auto-detected by generate_plots.py)")
    print(f"\nNext step: regenerate plots with REAL baseline data:")
    print(f"  python training/scripts/generate_plots.py")


if __name__ == "__main__":
    main()
