"""Second probe — check broader range including fallbacks and gpt-5-nano with bigger budget."""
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


def probe(client, model: str, *, use_completion_tokens=False, budget=600) -> tuple[bool, str]:
    try:
        kwargs = dict(
            model=model,
            messages=[{"role": "user", "content": 'Respond ONLY with JSON: {"action_type":"check_prerequisites"}'}],
        )
        if use_completion_tokens:
            kwargs["max_completion_tokens"] = budget
        else:
            kwargs["max_tokens"] = budget
        r = client.chat.completions.create(**kwargs)
        text = (r.choices[0].message.content or "").strip()
        usage = r.usage
        reasoning = 0
        if usage and hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
            reasoning = getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or 0
        msg = f"OK len={len(text)} reasoning={reasoning}"
        if text:
            msg += f" -> {text[:60]!r}"
        return True, msg
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:120]}"


hf = OpenAI(api_key=os.environ["HF_TOKEN"], base_url="https://router.huggingface.co/v1")
oai = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url="https://api.openai.com/v1")

print("HF Router")
print("-" * 70)
for m in ["Qwen/Qwen2.5-72B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
          "meta-llama/Llama-3.3-70B-Instruct",
          "mistralai/Mistral-Small-3.2-24B-Instruct-2506"]:
    ok, msg = probe(hf, m)
    print(f"  {'✓' if ok else '✗'} {m:50s} {msg}")

print()
print("OpenAI")
print("-" * 70)
# First try chat-completion models with max_tokens
for m in ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"]:
    ok, msg = probe(oai, m)
    print(f"  {'✓' if ok else '✗'} {m:50s} {msg}")

# gpt-5 family with max_completion_tokens + bigger budget
print()
print("OpenAI gpt-5 family (max_completion_tokens=2000)")
print("-" * 70)
for m in ["gpt-5", "gpt-5-mini", "gpt-5-nano"]:
    ok, msg = probe(oai, m, use_completion_tokens=True, budget=2000)
    print(f"  {'✓' if ok else '✗'} {m:50s} {msg}")
