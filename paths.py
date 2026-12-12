"""Project paths that stay correct whatever the current working directory is."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
