import sys
from pathlib import Path

# Let test modules share fixtures and constants (test_cli imports test_agent).
sys.path.insert(0, str(Path(__file__).parent))
