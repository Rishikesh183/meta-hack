"""Run inference on a SINGLE task for quick smoke testing of an LLM.

Usage:
  TASK=pan_aadhaar_link SEED=42 MODEL_NAME=gpt-5-nano \\
    API_BASE_URL=https://api.openai.com/v1 python scripts/run_single_task.py
"""
import os
import sys
from pathlib import Path

# Load .env
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip("'\""))

TASK = os.environ.get("TASK", "pan_aadhaar_link")
SEED = int(os.environ.get("SEED", "42"))

# Ensure env-specific overrides propagate before importing inference.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference import run_task, EnvClient, MODEL_NAME, API_BASE_URL, API_KEY
from openai import OpenAI

print(f"Model: {MODEL_NAME}")
print(f"Base:  {API_BASE_URL}")
print(f"Task:  {TASK}  Seed: {SEED}")
print(f"Key:   {('set (' + (API_KEY[:6] + '...') + ')') if API_KEY else 'NOT SET'}")
print("=" * 70)

llm = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
env = EnvClient(os.environ.get("ENV_BASE_URL", "http://localhost:7860"))

try:
    env.health()
except Exception as e:
    print(f"ERROR: cannot reach env server at {env.base_url}: {e}")
    sys.exit(1)

score = run_task(env, llm, TASK, seed=SEED)
print()
print(f"FINAL SCORE: {score:.3f}")

env.close()
