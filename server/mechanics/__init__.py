"""
server.mechanics — injectable environmental mechanics.

These modules extend the base fault taxonomy with higher-order challenges:

  * schema_drift         — mid-episode policy / rule changes (Patronus theme)
  * bribery              — corrupt-clerk moral temptation + anti-corruption grader
  * partial_observability — paid inspect actions (Theme 3.1 world-modeling)

Each mechanic is a self-contained module that owns:
  - Its own RNG (seeded from the episode fault RNG).
  - A ``*State`` dataclass holding per-episode bookkeeping.
  - An ``*Injector`` / mechanic class exposing ``maybe_*`` entry points that
    env.py calls during dispatch.
  - A ``serialize_for_observation(state) -> dict`` helper producing a
    view safe for LLM consumption.

They never mutate task_state directly; they return structured events that
env.py routes to the appropriate task handler (respecting the 'no hard
blocks, only realistic consequences' philosophy).
"""
