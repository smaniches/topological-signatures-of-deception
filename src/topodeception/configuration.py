"""Versioned experiment configuration, resolved independently of the working directory."""

import json
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    path = Path(path)
    return json.loads((path if path.is_absolute() else REPOSITORY_ROOT / path).read_text())
