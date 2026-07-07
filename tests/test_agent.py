import sys
import os

# Add the project root to the python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__line__), '..')))

def test_agent_import():
    try:
        from src.agent import act
        assert callable(act), "Agent 'act' function should be callable"
    except ImportError as e:
        assert False, f"Failed to import agent: {e}"
