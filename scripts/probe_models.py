"""Probe which Qwen3 / GPT-5 model IDs are reachable via the configured routers."""
import os, sys
from pathlib import Path

# Load .env
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip("'\""))

from openai import OpenAI, OpenAIError

QWEN_CANDIDATES = [
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-30B-A3B-Instruct",
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-4B",
]

GPT5_CANDIDATES = [
    "gpt-5",
    "gpt-5-turbo",
    "gpt-5-mini",
    "gpt-5-nano",
]


def probe(client: OpenAI, model: str) -> tuple[bool, str]:
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "say hi"}],
            max_tokens=4,
        )
        text = (r.choices[0].message.content or "").strip()
        return True, f"OK: {text[:40]}"
    except OpenAIError as e:
        return False, str(e)[:120]
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:120]}"


def main():
    print("=" * 70)
    print("QWEN3 via HuggingFace Router")
    print("=" * 70)
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        print("SKIP: HF_TOKEN not set")
    else:
        hf = OpenAI(api_key=hf_token, base_url="https://router.huggingface.co/v1")
        for m in QWEN_CANDIDATES:
            ok, msg = probe(hf, m)
            flag = "✓" if ok else "✗"
            print(f"  {flag} {m:50s} {msg}")

    print()
    print("=" * 70)
    print("GPT-5 via OpenAI")
    print("=" * 70)
    oai_key = os.environ.get("OPENAI_API_KEY", "")
    if not oai_key:
        print("SKIP: OPENAI_API_KEY not set")
    else:
        oai = OpenAI(api_key=oai_key, base_url="https://api.openai.com/v1")
        for m in GPT5_CANDIDATES:
            ok, msg = probe(oai, m)
            flag = "✓" if ok else "✗"
            print(f"  {flag} {m:50s} {msg}")


if __name__ == "__main__":
    main()
