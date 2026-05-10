"""Detailed probe: gpt-5 family quota + cost estimate for a typical run."""
import os
from pathlib import Path

env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip("'\""))

from openai import OpenAI

oai = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url="https://api.openai.com/v1")

for m in ["gpt-5", "gpt-5-mini", "gpt-5-nano"]:
    print(f"\n{'='*70}\n{m}\n{'='*70}")
    try:
        r = oai.chat.completions.create(
            model=m,
            messages=[{"role": "user", "content": "Reply with JSON only: {\"action_type\":\"check_prerequisites\"}"}],
            max_completion_tokens=500,
        )
        text = (r.choices[0].message.content or "").strip()
        u = r.usage
        print(f"✓ WORKS")
        print(f"  Reply: {text!r}")
        print(f"  Usage: prompt={u.prompt_tokens}  completion={u.completion_tokens}  total={u.total_tokens}")
        if u.completion_tokens_details:
            print(f"  Reasoning tokens: {u.completion_tokens_details.reasoning_tokens}")
    except Exception as e:
        msg = str(e)
        print(f"✗ BLOCKED")
        print(f"  {msg[:300]}")
