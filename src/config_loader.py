"""
config_loader.py
────────────────
Loads config.py if it exists (has real API keys),
falls back to config_template.py otherwise.
"""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

try:
    config = importlib.import_module("config")
except ModuleNotFoundError:
    config = importlib.import_module("config_template") 