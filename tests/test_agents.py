from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.agents.intent_agent import IntentAgent


def test_intent_agent_creation():
    agent = IntentAgent()
    assert agent.name == "intent_agent"
