"""
server.memory — cross-episode memory (Theme 4 self-improvement).

The agent accumulates learned patterns across episodes (within a training
run) via ``CrossEpisodeMemory``. The env:

  * loads relevant prior patterns on ``reset`` (injected into the initial
    observation under ``learned_patterns``).
  * records the trajectory + outcome on episode end so the memory can
    extract new patterns for future episodes.

This enables the agent to self-improve without re-learning obvious facts
(e.g. 'clerk X is corrupt', 'PUC certificates older than 30 days get
rejected') on every fresh episode.
"""
