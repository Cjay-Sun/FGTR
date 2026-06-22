"""Put the repo root on sys.path so scripts run via either
``python scripts/x.py`` or ``python -m scripts.x``."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
