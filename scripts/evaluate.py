"""
Evaluation script — run a policy across all tasks for N seeds and produce
a results JSON ready to feed into the pitch-deck tables.

The script supports three policy sources:
  * --policy heuristic   → scripts.baselines.make_heuristic_policy
  * --policy random      → scripts.baselines.make_random_policy
  * --policy llm         → OpenAI-compatible endpoint (Qwen, GPT-5, etc.)
  * --policy checkpoint  → a local HF-format model directory (post-training)

Output: ``artifacts/eval/<policy>_<timestamp>.json`` with:
  - per-task mean/min/max/std/completion_rate
  - per-dimension score breakdown averaged across episodes
  - per-episode rollout metadata

Usage::

    # GPT-5 baseline on all tasks
    API_BASE_URL=https://api.openai.com/v1 OPENAI_API_KEY=... \\
    python scripts/evaluate.py --policy llm --model gpt-5 --seeds 10

    # After training, evaluate the trained checkpoint
    python scripts/evaluate.py --policy checkpoint --ckpt artifacts/training/checkpoints/iter_0100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.env_adapter import RolloutResult, batch_rollout  # noqa: E402
from scripts.baselines import (  # noqa: E402
    make_heuristic_policy, make_random_policy, summarize, save,
)


# ──────────────────────────────────────────────────────────────────────
# POLICY FACTORIES
# ──────────────────────────────────────────────────────────────────────

def make_openai_policy(
    model_name: str,
    base_url: str,
    api_key: Optional[str],
    temperature: float = 0.6,
    max_tokens: int = 400,
) -> Callable[[str, int], str]:
    """Policy backed by any OpenAI-compatible chat endpoint."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)

    is_reasoning = any(
        model_name.lower().split("/")[-1].startswith(p)
        for p in ("gpt-5", "o1-", "o3-", "o4-")
    )

    def policy(prompt: str, step_idx: int) -> str:
        try:
            if is_reasoning:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=max_tokens * 5,
                )
            else:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature, max_tokens=max_tokens,
                )
            return resp.choices[0].message.content or '{"action_type": "check_status"}'
        except Exception as e:
            return f'{{"action_type": "check_status", "parameters": {{}} }}  # err: {e}'
    return policy


def make_checkpoint_policy(ckpt_dir: str) -> Callable[[str, int], str]:
    """Policy backed by a locally-saved HF checkpoint (post-training)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()
    gen_cfg = GenerationConfig(
        do_sample=False, temperature=1.0, max_new_tokens=180,
        pad_token_id=tok.pad_token_id,
    )

    def policy(prompt: str, step_idx: int) -> str:
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=4096)
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, generation_config=gen_cfg)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return tok.decode(new_tokens, skip_special_tokens=True)

    return policy


# ──────────────────────────────────────────────────────────────────────
# AGGREGATION — adds per-dimension means to the summary
# ──────────────────────────────────────────────────────────────────────

def aggregate_dim_scores(results: List[RolloutResult]) -> Dict[str, Any]:
    by_task: Dict[str, List[RolloutResult]] = {}
    for r in results:
        by_task.setdefault(r.task, []).append(r)
    out: Dict[str, Any] = {}
    for task, rs in by_task.items():
        dim_means: Dict[str, float] = {}
        # Collect all dim names present across rollouts
        dim_names = set()
        for r in rs:
            dim_names.update(r.dim_scores.keys())
        for dname in sorted(dim_names):
            vals = [
                r.dim_scores.get(dname, 0.0)
                for r in rs
                if dname in r.dim_scores
            ]
            if vals:
                dim_means[dname] = round(sum(vals) / len(vals), 4)
        out[task] = dim_means
    return out


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate a policy.")
    parser.add_argument(
        "--policy", choices=["heuristic", "random", "llm", "checkpoint"],
        default="heuristic",
    )
    parser.add_argument(
        "--tasks", nargs="+",
        default=[
            "pan_aadhaar_link", "passport_fresh", "driving_licence",
            "vehicle_registration", "marriage_life_event",
        ],
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--faults-off", action="store_true")
    parser.add_argument("--innovation-off", action="store_true")
    parser.add_argument("--out", default=None)
    # LLM mode options
    parser.add_argument(
        "--model", default=os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct",
    )
    parser.add_argument(
        "--base-url", default=os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1",
    )
    parser.add_argument(
        "--api-key", default=os.getenv("HF_TOKEN") or os.getenv("API_KEY")
        or os.getenv("OPENAI_API_KEY"),
    )
    # Checkpoint mode options
    parser.add_argument("--ckpt", help="Local HF checkpoint dir (checkpoint mode)")
    args = parser.parse_args()

    if args.policy == "heuristic":
        policy = make_heuristic_policy()
        label = "heuristic"
    elif args.policy == "random":
        policy = make_random_policy(rng_seed=42)
        label = "random"
    elif args.policy == "llm":
        policy = make_openai_policy(
            model_name=args.model, base_url=args.base_url, api_key=args.api_key,
        )
        label = f"llm:{args.model.split('/')[-1]}"
    else:
        if not args.ckpt:
            raise SystemExit("--policy checkpoint requires --ckpt <dir>")
        policy = make_checkpoint_policy(args.ckpt)
        label = f"ckpt:{os.path.basename(args.ckpt)}"

    seeds = list(range(args.seeds))
    t0 = time.time()
    results = batch_rollout(
        policy_fn=policy, tasks=args.tasks, seeds=seeds,
        faults_enabled=not args.faults_off,
        innovation_enabled=not args.innovation_off,
    )
    elapsed = time.time() - t0

    summary = summarize(results)
    dim_agg = aggregate_dim_scores(results)

    payload = {
        "policy": label,
        "tasks": args.tasks,
        "seeds": seeds,
        "faults_enabled": not args.faults_off,
        "innovation_enabled": not args.innovation_off,
        "elapsed_seconds": round(elapsed, 2),
        "summary": summary,
        "dim_scores_per_task": dim_agg,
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
        f"artifacts/eval/{label}_{int(time.time())}.json"
    )
    save(out, payload)
    print(json.dumps(summary, indent=2))
    print("\nDim scores per task:")
    print(json.dumps(dim_agg, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
