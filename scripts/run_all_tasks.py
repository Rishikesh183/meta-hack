"""Run all 4 tasks on the configured LLM and print a summary table.

Usage:
  MODEL_NAME=gpt-5-nano API_BASE_URL=https://api.openai.com/v1 \\
    SEED=42 python scripts/run_all_tasks.py
"""
import os
import sys
import time
from pathlib import Path

env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip("'\""))

SEED = int(os.environ.get("SEED", "42"))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference import run_task, EnvClient, MODEL_NAME, API_BASE_URL, API_KEY, TASKS
from openai import OpenAI

print("=" * 70)
print(f"Model: {MODEL_NAME}")
print(f"Base:  {API_BASE_URL}")
print(f"Seed:  {SEED}")
print("=" * 70)

llm = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
env = EnvClient(os.environ.get("ENV_BASE_URL", "http://localhost:7860"))

try:
    env.health()
except Exception as e:
    print(f"ERROR: cannot reach env server at {env.base_url}: {e}")
    sys.exit(1)

results = {}
t_total = time.time()
for task in TASKS:
    t0 = time.time()
    score = run_task(env, llm, task, seed=SEED)
    dur = time.time() - t0
    results[task] = (score, dur)
    print(f"\n[{task}] score={score:.3f}  time={dur:.1f}s")
    print()

print()
print("=" * 70)
print(f"SUMMARY — {MODEL_NAME} @ seed={SEED}")
print("=" * 70)
print(f"{'Task':<28} {'Score':>8} {'Time':>8}")
print("-" * 70)
total = 0.0
for task, (score, dur) in results.items():
    print(f"{task:<28} {score:>8.3f} {dur:>7.1f}s")
    total += score
avg = total / len(results) if results else 0.0
print("-" * 70)
print(f"{'AVERAGE':<28} {avg:>8.3f} {time.time()-t_total:>7.1f}s")
print("=" * 70)

env.close()
