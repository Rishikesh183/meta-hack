"""Showcase GPT-5 handling an AMBIGUOUS_REJECTION end-to-end.

This bypasses the HTTP server so we can force 100% ambiguous rejections
and observe how the LLM investigates without any explicit hint from the
env.

Usage:
  OPENROUTER_API_KEY=sk-or-... \\
    MODEL_NAME=openai/gpt-5 \\
    API_BASE_URL=https://openrouter.ai/api/v1 \\
    python scripts/test_ambiguous_with_llm.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Load .env so the user doesn't have to export everything manually.
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI

from inference import (
    SYSTEM_PROMPT,
    ACTION_SEMANTICS,
    parse_action,
    build_prompt,
    _call_llm_with_retry,
    API_BASE_URL,
    API_KEY,
    MODEL_NAME,
)
from server.env import GovtServicesEnv
from server.models import Action, ActionType, TaskId


TASK = "pan_aadhaar_link"  # shortest task, so ambiguous rejection is on submit
SEED = 7


def _obs_to_dict(obs) -> dict:
    """Serialize pydantic Observation to the plain dict that build_prompt expects."""
    return obs.model_dump() if hasattr(obs, "model_dump") else obs.dict()


def main() -> None:
    if not API_KEY:
        print("ERROR: no API key found (set OPENROUTER_API_KEY in .env).")
        sys.exit(1)

    print(f"Model: {MODEL_NAME}")
    print(f"Base:  {API_BASE_URL}")
    print(f"Task:  {TASK}  seed={SEED}")
    print(f"Config: rejection_rate=1.0  ambiguous_split=1.0  (every submit gets AN AMBIGUOUS rejection)")
    print("=" * 72)

    env = GovtServicesEnv(seed=SEED, faults_enabled=True)
    reset = env.reset_for_http(TASK, seed=SEED)

    # Force conditions so ambiguous rejection DEFINITELY fires on submit.
    env._fault_injector.payment_rate = 0.0
    env._fault_injector.downtime_rate = 0.0
    env._fault_injector.rejection_rate = 1.0
    env._fault_injector.ambiguous_split = 1.0

    llm = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    observation = _obs_to_dict(reset)
    rewards: list[float] = []
    max_steps = observation.get("max_steps", 20)

    print(f"\n[START] task={TASK} env=govt-services-navigator model={MODEL_NAME}", flush=True)

    for step_num in range(1, max_steps + 1):
        last_reward = rewards[-1] if rewards else 0.0
        user_prompt = build_prompt(observation, step_num, last_reward=last_reward)

        # Show the key fields each step so we can assess the agent's reasoning surface.
        pending_rej = observation.get("pending_rejection")
        if pending_rej:
            print(f"\n  [OBS step {step_num}] pending_rejection keys visible to agent: "
                  f"code={pending_rej.get('code')}  is_ambiguous={pending_rej.get('is_ambiguous')}  "
                  f"suggested_fix_target={pending_rej.get('suggested_fix_target')}  "
                  f"wrong_guesses_so_far={observation.get('ambiguous_wrong_guesses', 0)}")

        messages.append({"role": "user", "content": user_prompt})
        if len(messages) > 21:
            messages = [messages[0]] + messages[-20:]

        model_output = _call_llm_with_retry(llm, messages)
        messages.append({"role": "assistant", "content": model_output})

        action_type, parameters = parse_action(model_output)

        # Execute against env directly — bypass HTTP.
        result = env.step_for_http(Action(
            action_type=ActionType(action_type), parameters=parameters,
        ))
        observation = _obs_to_dict(result.observation)
        reward = result.reward
        done = result.done
        rewards.append(reward)
        err = observation.get("last_action_error") or "null"

        action_str = f"{action_type}({json.dumps(parameters) if parameters else ''})"
        print(f"[STEP] step={step_num} action={action_str} reward={reward:.2f} "
              f"done={'true' if done else 'false'} error={err}", flush=True)

        if done:
            break

    fs = env._task_state.fault_state
    final = rewards[-1] if rewards else 0.0

    print("\n" + "=" * 72)
    print(f"FINAL SCORE: {final:.3f}")
    print(f"Total steps: {len(rewards)}")
    print(f"Ambiguous rejections fired: "
          f"{sum(1 for e in fs.fault_events if e['type'] == 'ambiguous_rejection')}")
    print(f"Wrong guesses on ambiguous: {fs.ambiguous_wrong_guesses}")
    print(f"Ambiguous rejections resolved: {fs.ambiguous_rejections_resolved}")

    # Print the grader breakdown so we can see the ambiguous_recovery sub-score.
    from server.grader import grade_trajectory
    grade = grade_trajectory(TaskId(TASK), env._task_state, env._trajectory)
    print(f"\nFinal grader score: {grade.score:.3f}")
    print(f"Dimension breakdown:")
    for d in grade.breakdown:
        print(f"  {d.name:<20} {d.score:.3f}  ({d.feedback})")


if __name__ == "__main__":
    main()
