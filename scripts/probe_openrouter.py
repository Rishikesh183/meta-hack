"""Probe OpenRouter for gpt-5 / Qwen3 accessibility."""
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

key = os.environ.get("OPENROUTER_API_KEY")
if not key:
    print("OPENROUTER_API_KEY not set")
    raise SystemExit(1)

cli = OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1")

CANDIDATES = [
    "openai/gpt-5",
    "openai/gpt-5-mini",
    "openai/gpt-5-nano",
    "openai/gpt-4o",
    "openai/gpt-4o-mini",
    "qwen/qwen3-32b",
    "qwen/qwen3-14b-instruct",
    "qwen/qwen-2.5-72b-instruct",
    "anthropic/claude-3.5-sonnet",
    "meta-llama/llama-3.3-70b-instruct",
]


def probe(model: str) -> tuple[bool, str]:
    try:
        # Try non-reasoning first (max_tokens)
        kwargs = dict(
            model=model,
            messages=[{"role": "user", "content": 'Reply with ONLY: {"action_type":"check_prerequisites"}'}],
            max_tokens=100,
        )
        # OpenRouter requires HTTP-Referer/X-Title headers for some models; SDK handles via extra_headers
        r = cli.chat.completions.create(**kwargs, extra_headers={
            "HTTP-Referer": "https://github.com/mvardhan/govt-services-navigator",
            "X-Title": "govt-services-navigator-bench",
        })
        text = (r.choices[0].message.content or "").strip()
        u = r.usage
        return True, f"OK completion={u.completion_tokens} -> {text[:50]!r}"
    except Exception as e:
        msg = str(e)
        # If max_tokens rejected, try max_completion_tokens
        if "max_tokens" in msg and "not supported" in msg:
            try:
                r = cli.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": 'Reply with ONLY: {"action_type":"check_prerequisites"}'}],
                    max_completion_tokens=600,
                    extra_headers={
                        "HTTP-Referer": "https://github.com/mvardhan/govt-services-navigator",
                        "X-Title": "govt-services-navigator-bench",
                    },
                )
                text = (r.choices[0].message.content or "").strip()
                u = r.usage
                return True, f"OK (reasoning) completion={u.completion_tokens} -> {text[:50]!r}"
            except Exception as e2:
                return False, f"{type(e2).__name__}: {str(e2)[:150]}"
        return False, f"{type(e).__name__}: {msg[:150]}"


print(f"Using key: {key[:12]}...{key[-6:]}")
print("=" * 70)
for m in CANDIDATES:
    ok, msg = probe(m)
    print(f"  {'✓' if ok else '✗'} {m:45s} {msg}")
