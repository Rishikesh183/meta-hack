"""
Pytest configuration.

By default we disable fault injection so the existing behavioural tests stay
fully deterministic.  Tests that specifically exercise the fault system
construct ``GovtServicesEnv(faults_enabled=True, seed=...)`` explicitly.
"""

from __future__ import annotations

import os


def pytest_configure(config):
    # FAULTS_ENABLED=0 is honoured by server.env._faults_enabled_default().
    # We only set it if it is not already set so that a run invoked as
    # ``FAULTS_ENABLED=1 pytest`` still exercises the fault pipeline.
    os.environ.setdefault("FAULTS_ENABLED", "0")
