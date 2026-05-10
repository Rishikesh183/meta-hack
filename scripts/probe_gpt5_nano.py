"""Quick probe for gpt-5-nano with correct parameter name."""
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

try:
    r = oai.chat.completions.create(
        model="gpt-5-nano",
        messages=[{"role": "user", "content": "Reply with JSON only: {\"action_type\": \"check_prerequisites\"}"}],
        max_completion_tokens=50,
    )
    print("gpt-5-nano reply:", (r.choices[0].message.content or "").strip())
    print("usage:", r.usage)
except Exception as e:
    print("Error:", e)
